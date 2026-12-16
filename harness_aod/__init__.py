"""Area Occupancy Detection's own harness tooling, on top of the harness.

The harness (``harness``) knows nothing about this integration; its bundled
plugin (``harness.plugins.aod``) knows only what anyone needs to run it in
a house -- its config keys and releases. This package is what developing
it needs, and it reads the integration's own code to do it:

- ``new --entry-version 18`` seeds a pre-subentry entry, so starting the
  instance runs the real migration;
- ``new --seed-db`` writes the history straight into the integration's
  database (``seed_db``), ``--no-priors`` without the priors it implies;
- ``verify`` builds an instance and runs every check (``verify``);
- ``shots`` captures the documentation screenshots (``screenshots``);
- ``upgrade-base`` and ``upgrade`` live on a release, swap in another and
  diff (``upgrade``).

It replaces the bundled ``aod`` plugin through this repo's
``pyproject.toml``, so ``--with aod`` here gets all of it.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from harness import storage
from harness.history import AreaHistory
from harness.instance import Instance
from harness.plugins import BuildContext, Configured, PluginError
from harness.plugins.aod import DOMAIN, TITLE, AodPlugin, area_config, entry_options
from harness.sources import LOCAL, REF, Source

from custom_components.area_occupancy.const import CONF_VERSION

#: Entry version whose areas still live in the legacy ``areas`` list.
LEGACY_ENTRY_VERSION = 18

#: Entry versions ``--entry-version`` can seed.
SUPPORTED_ENTRY_VERSIONS = (LEGACY_ENTRY_VERSION, CONF_VERSION)

#: The legacy entry's key for its list of areas.
CONF_AREAS = "areas"


def legacy_entry(profile: Any) -> dict[str, Any]:
    """A v18 entry: every area in the legacy list, no subentries.

    Starting an instance with it runs the integration's real v18 -> v19
    migration (and every one after).
    """
    return storage.config_entry(
        DOMAIN,
        title=TITLE,
        data={CONF_AREAS: [area_config(area, profile) for area in profile.areas]},
        options=entry_options(profile),
        version=LEGACY_ENTRY_VERSION,
        # A legacy entry predates the minor version being used for
        # anything, so it carries the 1 that v18 instances have on disk.
        minor_version=1,
    )


def entry_id(instance: Instance) -> str:
    """The instance's Area Occupancy Detection config entry id."""
    return str(instance.integration("aod")["entry_id"])


def read_entry(config_dir: Path) -> dict[str, Any] | None:
    """The integration's config entry as it is on disk, if there is one."""
    entries = storage.read_config_entries(config_dir, DOMAIN)
    return entries[0] if entries else None


def wait_for_entry(instance: Instance) -> dict[str, Any]:
    """Wait for the integration's entry to set up, and return it."""
    return instance.wait_for_config_entry(DOMAIN, entry_id(instance))


class AodDevPlugin(AodPlugin):
    """The bundled plugin, plus what developing the integration needs."""

    def add_build_arguments(self, parser: argparse.ArgumentParser) -> None:
        """``--entry-version`` and ``--no-priors``."""
        parser.add_argument(
            "--entry-version",
            type=int,
            default=None,
            choices=SUPPORTED_ENTRY_VERSIONS,
            help=(
                f"[aod] config entry version to seed; {LEGACY_ENTRY_VERSION} seeds a "
                "pre-subentry entry so startup runs the real migration "
                "(default: whatever the installed code writes)"
            ),
        )
        parser.add_argument(
            "--no-priors",
            action="store_true",
            help="[aod] with --seed-db, seed intervals but not the priors they imply",
        )

    def configure(self, context: BuildContext) -> Configured:
        """Seed a legacy entry when asked, else the bundled plugin's.

        Raises:
            PluginError: If ``--entry-version`` names the current version
                but the installed code writes another.
        """
        wanted = context.options.get("entry_version")
        if wanted != LEGACY_ENTRY_VERSION:
            configured = super().configure(context)
            seeded = configured.meta["entry_version"]
            if wanted is not None and wanted != seeded:
                raise PluginError(
                    f"--entry-version {wanted}: the installed {TITLE} writes v{seeded}"
                )
            return configured
        entry = legacy_entry(context.profile)
        return Configured(
            entries=[entry],
            meta={"entry_id": entry["entry_id"], "entry_version": LEGACY_ENTRY_VERSION},
        )

    def seed_history(
        self,
        context: BuildContext,
        histories: Mapping[str, AreaHistory],
        meta: Mapping[str, Any],
    ) -> dict[str, int] | None:
        """Write the history into the integration's database."""
        from . import seed_db  # noqa: PLC0415

        return seed_db.write(
            context.config_dir,
            context.profile,
            histories,
            entry_id=str(meta["entry_id"]),
            with_priors=not context.options.get("no_priors"),
        )

    def add_commands(self, subparsers: Any, available: Mapping[str, Any]) -> None:
        """``verify``, ``shots``, ``upgrade-base`` and ``upgrade``."""
        from . import commands  # noqa: PLC0415

        commands.add(subparsers, dict(available))

    def migrate_meta(self, meta: dict[str, Any]) -> None:
        """Describe an instance built before plugins as one with ``aod`` in it.

        Its ``entry_id`` and ``entry_version`` move under the integration;
        its code was this checkout's, or (an upgrade base) the ref it
        recorded.
        """
        if "entry_id" not in meta:
            return
        checkout = self.local_path(Path.cwd())
        code = meta.get("code") or {}
        if code.get("ref") not in (None, "working") and checkout is not None:
            source = Source(REF, str(code["ref"]), str(checkout.parent.parent))
        elif checkout is not None:
            source = Source(LOCAL, str(checkout.resolve()))
        else:
            return
        meta["integrations"]["aod"] = {
            "domain": DOMAIN,
            "asset": self.release_asset,
            "source": source.to_meta(),
            "version": code.get("version", "?"),
            "local": False,
            "entry_id": meta.pop("entry_id"),
            "entry_version": meta.pop("entry_version", None),
        }


#: The plugin this repo's ``pyproject.toml`` registers as ``aod``.
plugin = AodDevPlugin()
