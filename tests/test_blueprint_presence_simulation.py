"""The presence simulation blueprint (#924), run by Home Assistant itself."""

from datetime import datetime, timedelta
from pathlib import Path
import shutil
from typing import Any

from freezegun.api import FrozenDateTimeFactory
import pytest
from pytest_homeassistant.common import async_fire_time_changed

from homeassistant.core import HomeAssistant, ServiceCall, SupportsResponse
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util

BLUEPRINT = Path(__file__).parents[1] / "blueprints" / "presence_simulation.yaml"
MEMORY = "input_text.sim"
LIGHTS = ["light.one", "light.two"]


class House:
    """A home with two lights, a memory helper and a stand-in for AOD."""

    def __init__(self, hass: HomeAssistant, freezer: FrozenDateTimeFactory) -> None:
        """Start with everyone out, the sun down and nothing switched on."""
        self.hass: HomeAssistant = hass
        self.freezer: FrozenDateTimeFactory = freezer
        self.chance: float = 1.0
        self.weeks: int = 4
        self.global_prior: float | None = 0.3
        self.asked: int = 0
        self.inputs: dict[str, str] = {}

    async def setup(self) -> None:
        """Install the blueprint as one automation."""
        hass = self.hass
        target = Path(hass.config.path("blueprints/automation/aod"))

        def install() -> None:
            target.mkdir(parents=True, exist_ok=True)
            _ = shutil.copy(BLUEPRINT, target)

        await hass.async_add_executor_job(install)

        async def priors(call: ServiceCall) -> dict[str, Any]:
            assert call.data == {"area_id": "lounge"}
            self.asked += 1
            now = dt_util.now()
            slot = f"{now.weekday()},{now.hour}"
            return {
                "areas": {
                    "Lounge": {
                        "global_prior": self.global_prior,
                        "current_slot": slot,
                        "slots_baseline": {slot: self.chance},
                        "data_points": {slot: self.weeks},
                    }
                }
            }

        async def switch(call: ServiceCall) -> None:
            new = "on" if call.service == "turn_on" else "off"
            ids = call.data["entity_id"]
            for entity_id in [ids] if isinstance(ids, str) else ids:
                self.hass.states.async_set(entity_id, new, context=call.context)

        hass.services.async_register(
            "area_occupancy",
            "get_time_priors",
            priors,
            supports_response=SupportsResponse.ONLY,
        )
        for service in ("turn_on", "turn_off"):
            hass.services.async_register("light", service, switch)
        hass.states.async_set("zone.home", "0")
        hass.states.async_set("sun.sun", "below_horizon", {"elevation": -10})
        for light in LIGHTS:
            hass.states.async_set(light, "off")
        assert await async_setup_component(hass, "homeassistant", {})
        assert await async_setup_component(
            hass, "input_text", {"input_text": {"sim": {}}}
        )
        assert await async_setup_component(
            hass,
            "automation",
            {
                "automation": {
                    "id": "sim",
                    "alias": "sim",
                    "use_blueprint": {
                        "path": "aod/presence_simulation.yaml",
                        "input": {
                            "area": "lounge",
                            "lights": LIGHTS,
                            "memory": MEMORY,
                            **self.inputs,
                        },
                    },
                }
            },
        )
        await hass.async_block_till_done()
        assert self.state("automation.sim") == "on"

    async def minutes(self, count: int = 1) -> None:
        """Let time pass, a minute at a time."""
        for _ in range(count):
            _ = self.freezer.tick(timedelta(minutes=1))
            async_fire_time_changed(self.hass, dt_util.utcnow())
            await self.hass.async_block_till_done()

    async def set(self, entity_id: str, state: str, **attributes: Any) -> None:
        """Somebody or something else changes a state."""
        self.hass.states.async_set(entity_id, state, attributes)
        await self.hass.async_block_till_done()

    def state(self, entity_id: str) -> str:
        """An entity's state."""
        state = self.hass.states.get(entity_id)
        assert state is not None
        return state.state

    def lights(self) -> list[str]:
        """The two lights' states."""
        return [self.state(light) for light in LIGHTS]

    def mask(self) -> str:
        """Which lights the automation says it holds."""
        return self.state(MEMORY).partition("|")[2]


@pytest.fixture
async def house(hass: HomeAssistant, freezer: FrozenDateTimeFactory) -> House:
    """An evening with nobody home."""
    await hass.config.async_set_time_zone("UTC")
    freezer.move_to(datetime(2026, 12, 21, 19, 0, tzinfo=dt_util.UTC))
    house = House(hass, freezer)
    await house.setup()
    return house


async def test_follows_the_chance_after_a_wait(house: House) -> None:
    """Nothing at once; then on and off as the learned chance says."""
    await house.minutes()
    assert house.lights() == ["off", "off"]
    # The first decision comes at a random minute; count from when it does.
    for _ in range(20):
        await house.minutes()
        if house.lights() == ["on", "on"]:
            break
    assert house.lights() == ["on", "on"]
    assert house.mask() == "11"

    house.chance = 0
    await house.minutes(18)  # less than the shortest time on
    assert house.lights() == ["on", "on"]
    await house.minutes(25)
    assert house.lights() == ["off", "off"]
    assert house.mask() == "00"


async def test_leaves_the_lights_right_on_return(house: House) -> None:
    """A light that was on already stays on; the one it switched on goes off."""
    await house.set("light.two", "on")
    await house.minutes(21)
    assert house.lights() == ["on", "on"]
    assert house.mask() == "10"

    await house.set("zone.home", "1")
    assert house.lights() == ["off", "on"]
    assert house.state(MEMORY) == ""


@pytest.mark.parametrize("ends_on", ["off", "on"])
async def test_a_light_somebody_used_is_left_alone(house: House, ends_on: str) -> None:
    """Switched off (and perhaps on again) by hand: no longer the simulation's."""
    await house.minutes(21)
    await house.set("light.one", "off")
    if ends_on == "on":
        await house.set("light.one", "on")
    assert house.mask() == "x1"

    await house.minutes(90)
    assert house.lights() == [ends_on, "on"]
    await house.set("zone.home", "1")
    assert house.lights() == [ends_on, "off"]


async def test_a_light_dropping_out_is_not_somebody(house: House) -> None:
    """Unavailable and back again, as after a restart, is still ours."""
    await house.minutes(21)
    await house.set("light.one", "unavailable")
    await house.set("light.one", "on")
    assert house.mask() == "11"


async def test_off_when_it_gets_light_or_late(house: House) -> None:
    """No new light after sunrise or bedtime, and a used light is forgotten."""
    await house.minutes(21)
    await house.set("light.one", "off")
    house.freezer.move_to(datetime(2026, 12, 21, 23, 0, tzinfo=dt_util.UTC))
    await house.minutes(41)
    assert house.lights() == ["off", "off"]
    assert house.mask() == "00"

    house.freezer.move_to(datetime(2026, 12, 22, 19, 0, tzinfo=dt_util.UTC))
    await house.set("sun.sun", "above_horizon", elevation=10)
    asked = house.asked
    await house.minutes(41)
    assert house.lights() == ["off", "off"]
    assert house.asked == asked


@pytest.mark.parametrize(("global_prior", "weeks"), [(None, 4), (0.3, 1), (0.3, 0)])
async def test_unlearned_hours_stay_dark(
    house: House, global_prior: float | None, weeks: int
) -> None:
    """A new install reports a high chance it never learned."""
    house.global_prior = global_prior
    house.weeks = weeks
    await house.minutes(90)
    assert house.asked
    assert house.lights() == ["off", "off"]


async def test_does_nothing_while_somebody_is_home(house: House) -> None:
    """No memory, no calls and no switching."""
    await house.set("zone.home", "1")
    await house.minutes(90)
    assert not house.asked
    assert house.lights() == ["off", "off"]


async def test_an_away_switch_instead_of_the_zone(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """A switch that is on means away, whatever the zone counts."""
    await hass.config.async_set_time_zone("UTC")
    freezer.move_to(datetime(2026, 12, 21, 19, 0, tzinfo=dt_util.UTC))
    house = House(hass, freezer)
    house.inputs = {"away": "input_boolean.holiday"}
    hass.states.async_set("input_boolean.holiday", "on")
    await house.setup()
    await house.set("zone.home", "2")

    await house.minutes(21)
    assert house.lights() == ["on", "on"]

    await house.set("input_boolean.holiday", "off")
    assert house.lights() == ["off", "off"]
