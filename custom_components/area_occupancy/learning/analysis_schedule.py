"""When the analysis runs: its timer, and one run at a time.

The first run waits for Home Assistant to have started, then each run arms the
next, sooner after a failure. The coordinator starts and cancels this with its
other timers; the steps of a run are in :mod:`.analysis`.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
from typing import TYPE_CHECKING

from homeassistant.core import CALLBACK_TYPE, HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.event import async_track_point_in_time
from homeassistant.helpers.start import async_at_started
from homeassistant.util import dt as dt_util

from ..const import DOMAIN
from ..errors import failed, reason
from ..utils import format_area_names
from .analysis import run_full_analysis
from .removal import async_sweep_removed
from .statistics_store import one_wait

if TYPE_CHECKING:
    from ..coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)


class AnalysisSchedule:
    """The analysis timer, and whether an analysis is in progress."""

    def __init__(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Initialize with nothing armed."""
        self._coordinator: AreaOccupancyCoordinator = coordinator
        self._timer: CALLBACK_TYPE | None = None
        #: What the current analysis went on without, for whoever asked for it.
        self.problems: list[str] = []
        self._running: bool = False
        # Cancels the startup deferral of the first analysis (#881).
        self._at_started_remove: CALLBACK_TYPE | None = None

    async def async_start(self) -> None:
        """Start the historical data import timer.

        Uses async_at_started to ensure the analysis timer doesn't fire during
        Home Assistant bootstrap, which could cause startup timeouts.

        Note: No staggering needed with single-instance architecture.
        """
        if self._timer is not None:
            return

        async def _schedule_first_analysis(_: HomeAssistant) -> None:
            """Schedule the first analysis after HA is fully started."""
            self._at_started_remove = None
            # Unloaded before HA finished starting: arm nothing (#881).
            if self._coordinator.stop_requested or self._timer is not None:
                return

            # First analysis: 5 minutes after HA is fully started
            # This ensures we don't block bootstrap
            next_update = dt_util.utcnow() + timedelta(minutes=5)

            _LOGGER.info(
                "Home Assistant started - scheduling analysis timer for areas: %s",
                format_area_names(self._coordinator),
            )

            self._arm(next_update)

        # Use async_at_started to defer analysis until after bootstrap completes
        # This prevents the analysis from blocking HA startup
        self._at_started_remove = async_at_started(
            self._coordinator.hass, _schedule_first_analysis
        )

    def cancel_first_run(self) -> None:
        """Stop waiting for Home Assistant to start, if still waiting."""
        if self._at_started_remove is not None:
            self._at_started_remove()
            self._at_started_remove = None

    def disarm(self) -> None:
        """Cancel the waiting analysis, if there is one."""
        if self._timer is not None:
            self._timer()
            self._timer = None

    def _arm(self, when: datetime) -> None:
        """Run the analysis at ``when``, in place of any that is waiting."""
        self.disarm()
        self._timer = async_track_point_in_time(self._coordinator.hass, self.run, when)

    async def run(self, _now: datetime | None = None) -> None:
        """Run the analysis on its timer, which has nobody to tell if it fails."""
        _ = await self.async_analyse(_now)

    async def async_analyse(
        self, _now: datetime | None = None
    ) -> HomeAssistantError | None:
        """Analyse every area, and arm the timer for the next time.

        One at a time: a call while another runs only tries again later.

        Args:
            _now: Optional timestamp for the analysis run (used by timer)

        Returns:
            Why the analysis didn't complete, or None if it did.
        """
        coordinator = self._coordinator
        if _now is None:
            _now = dt_util.utcnow()

        # Don't start a new pipeline if HA is shutting down. The
        # EVENT_HOMEASSISTANT_STOP listener already cancelled the timer,
        # but a previously-fired timer's callback can still land here
        # before the listener runs.
        if coordinator.stop_requested:
            return failed("analysis_stopping")

        # Prevent concurrent analysis runs
        if self._running:
            _LOGGER.debug("Analysis already running, skipping this trigger")
            # Reschedule to try again later
            next_update = _now + timedelta(minutes=5)
            self._arm(next_update)
            return failed("analysis_running")

        # When the action asked for this run, the timer is still waiting. It
        # stays until the next one replaces it below: the call can be
        # cancelled with its automation, and something must run the next (#1178).
        self._running = True
        self.problems.clear()
        failure: HomeAssistantError | None = None
        try:
            # Run the full analysis chain
            with one_wait(coordinator.hass):
                await run_full_analysis(coordinator, _now)
                if not coordinator.stop_requested:
                    await coordinator.door_holds.async_learn_clear_times()
                if not coordinator.stop_requested:
                    await async_sweep_removed(coordinator)
        except (HomeAssistantError, OSError, RuntimeError) as err:
            _LOGGER.error("Failed to run historical analysis: %s", err)
            failure = (
                err  # it says which steps failed
                if isinstance(err, HomeAssistantError)
                and err.translation_domain == DOMAIN
                else failed("analysis_failed", error=reason(err))
            )
        except Exception as err:
            # Last-resort safety net — keeps the analysis timer alive
            _LOGGER.exception("Unexpected analysis error")
            failure = failed("analysis_failed", error=reason(err))
        finally:
            self._running = False

        # All exceptions are handled above, so this runs on every path.
        # If shutdown was signalled DURING the await above, the
        # EVENT_HOMEASSISTANT_STOP listener has already cancelled
        # the timer slot and set ``_stop_requested``. Re-arming
        # here would register a fresh callback that immediately
        # no-ops in the guard at the top of this method — and
        # would only be cleaned up later by ``async_shutdown``.
        # Skip the re-arm entirely.
        if coordinator.stop_requested:
            return failed("analysis_stopping")
        # Always reschedule — retry sooner on failure
        if failure is not None:
            next_update = _now + timedelta(minutes=15)
        else:
            next_update = _now + timedelta(
                seconds=coordinator.integration_config.analysis_interval
            )
        self._arm(next_update)
        if failure is None and self.problems:
            # Each was logged with its cause. The rest of the analysis is done,
            # so it isn't tried again sooner.
            parts = ", ".join(dict.fromkeys(self.problems))
            failure = failed("analysis_incomplete", parts=parts)
        return failure
