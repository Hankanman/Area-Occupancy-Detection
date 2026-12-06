"""Declarative descriptions of the instances the harness can build.

A profile is the single source of truth for one throwaway instance: which
areas exist, which mock sensors each area has, and how those sensors behave
relative to occupancy. Every other module derives its output from it --
``mock_config`` renders the entities into YAML, ``storage`` writes the config
entry that points at them, and ``history`` synthesises intervals that match
the declared correlations. Change a profile and all three follow.

A profile with a ``household`` is lived in by people (``household.py``):
areas are occupied by whoever is in them, so the house empties when
everyone is out, sleep is quiet, and doors open as people pass. A profile
without one gives each area its own routine chain, the original model.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from custom_components.area_occupancy.const import (
    CONF_APPLIANCES,
    CONF_BUTTON_SENSORS,
    CONF_CO2_SENSORS,
    CONF_COVER_SENSORS,
    CONF_CUSTOM_BINARY_SENSORS,
    CONF_CUSTOM_NUMERIC_SENSORS,
    CONF_DOOR_SENSORS,
    CONF_HUMIDITY_SENSORS,
    CONF_ILLUMINANCE_SENSORS,
    CONF_LOCK_SENSORS,
    CONF_MEDIA_DEVICES,
    CONF_MOTION_SENSORS,
    CONF_POWER_SENSORS,
    CONF_TEMPERATURE_SENSORS,
    CONF_WIFI_CLIENTS_SENSORS,
    CONF_WINDOW_SENSORS,
)
from custom_components.area_occupancy.data.entity_type import InputType

from .household import COUPLE, FAMILY, Household

#: Pulse triggers: someone walking in, or anyone crossing the threshold.
PULSE_ENTRY = "entry"
PULSE_CROSSING = "crossing"

#: How a binary channel's history is generated: a chain conditioned on
#: occupancy, a PIR's fixed-length detections, or an mmWave's presence.
MODEL_CHAIN = "chain"
MODEL_PIR = "pir"
MODEL_MMWAVE = "mmwave"
#: Household-driven models (each falls back to the chain without a
#: household): the front door lock, blinds, a light switch button, a PC's
#: power draw, and the phones on an access point.
MODEL_LOCK = "lock"
MODEL_COVER = "cover"
MODEL_BUTTON = "button"
MODEL_POWER = "power"
MODEL_WIFI = "wifi"
MODEL_DOOR = "door"
MODEL_APPLIANCE = "appliance"
MODEL_MEDIA = "media"

#: Floors an area can be on: id -> (name, level).
FLOORS: dict[str, tuple[str, int]] = {
    "ground_floor": ("Ground Floor", 0),
    "first_floor": ("First Floor", 1),
    "loft": ("Loft", 2),
}

#: What an appliance sensor is (``AreaSpec.appliances``), with a household.
APPLIANCE_KETTLE = "kettle"
APPLIANCE_OVEN = "oven"
APPLIANCE_DISHWASHER = "dishwasher"
APPLIANCE_LAMP = "lamp"
APPLIANCE_SCREEN = "screen"
#: Environmental physics (``environment.py``), with a household: CO2 that
#: builds and clears, heating-led temperature, shower-led humidity, and
#: daylight plus room lights.
MODEL_CO2 = "co2"
MODEL_TEMPERATURE = "temperature"
MODEL_HUMIDITY = "humidity"
MODEL_LIGHT = "light"


@dataclass(frozen=True, slots=True)
class NumericModel:
    """How a numeric sensor's readings differ between empty and occupied.

    With a household, ``occupied_mean`` is the reading for one person; more
    people push it further from ``empty_mean`` (two give 1.5 times the
    shift, three 1.75 times), as a crowded room is warmer and stuffier.

    Attributes:
        empty_mean: Mean reading while the area is empty.
        occupied_mean: Mean reading while one person is there.
        sd: Standard deviation applied to both means.
        decimals: Rounding applied to generated readings.
        awake_only: Only people awake count (light: a sleeper is in the
            dark). Otherwise sleepers count too (CO2 rises all night).
        minimum: Lowest value the helper accepts, when the means don't say
            (a count).
        maximum: Highest value the helper accepts, likewise.
    """

    empty_mean: float
    occupied_mean: float
    sd: float
    decimals: int = 1
    awake_only: bool = False
    minimum: float | None = None
    maximum: float | None = None

    def mean(self, awake: int, asleep: int) -> float:
        """The mean reading with this many people present.

        Args:
            awake: People there and awake.
            asleep: People there and asleep.

        Returns:
            The mean to draw a reading around.
        """
        people = awake if self.awake_only else awake + asleep
        if people <= 0:
            return self.empty_mean
        if people == 1:
            return self.occupied_mean
        scale = 2.0 * (1.0 - 0.5**people)
        return self.empty_mean + (self.occupied_mean - self.empty_mean) * scale


@dataclass(frozen=True, slots=True)
class ChannelSpec:
    """One class of mock sensor: how it is exposed, and how it behaves.

    ``p_active_occupied`` and ``p_active_empty`` are the correlation the
    generator aims for. The realised correlation drifts from them -- a sensor
    with a dwell time cannot track occupancy exactly -- so history generation
    measures what it actually produced and uses that as ground truth.

    Attributes:
        conf_key: Area config key the generated entity ids are written to.
        input_type: Integration input type the channel maps to.
        domain: Entity domain the mock entity lives in.
        device_class: Device class for the generated template entity.
        unit: Unit of measurement, for numeric channels.
        active_states: States the integration counts as evidence.
        idle_state: State used when the channel is not active.
        p_active_occupied: Target P(active | area occupied).
        p_active_empty: Target P(active | area empty).
        mean_active_minutes: Average length of one active stretch, so that
            generated history has realistic dwell times rather than a state
            change every slot.
        numeric: Reading model for numeric channels, ``None`` for binary ones.
        p_active_asleep: Target P(active) while everyone there is asleep;
            ``None`` treats a sleeper like an empty room. Household
            profiles only.
        pulse_on: ``PULSE_ENTRY`` (a PIR catching someone walking in) or
            ``PULSE_CROSSING`` (a door opened on the way in or out), when
            the sensor also fires on movement through the area's
            threshold. Household profiles only.
        pulse_seconds: How long one pulse holds the sensor on.
        pulse_probability: Chance one crossing fires it (a door left open
            doesn't).
        model: ``MODEL_CHAIN``, ``MODEL_PIR`` or ``MODEL_MMWAVE``. For a
            PIR, ``p_active_*`` and ``mean_active_minutes`` describe
            someone moving about, not the sensor being on.
        trigger_rate: PIR triggers per minute per person moving.
        hold_seconds: How long one PIR detection holds it on.
        blind_seconds: How long a PIR is blind after a detection.
        release_seconds: How long an mmWave sensor stays on after the
            room empties (its "unoccupied delay").
        phantoms_per_hour: Brief false mmWave detections in an empty room.
        sleeper_dropouts_per_hour: mmWave losing a sleeper for a minute or
            few.
        extra_states: Other idle states the helper offers (a blind is
            ``closed`` or ``open``).
    """

    conf_key: str
    input_type: InputType
    domain: str
    device_class: str | None = None
    unit: str | None = None
    active_states: tuple[str, ...] = ("on",)
    idle_state: str = "off"
    p_active_occupied: float = 0.5
    p_active_empty: float = 0.02
    mean_active_minutes: float = 5.0
    numeric: NumericModel | None = None
    p_active_asleep: float | None = None
    pulse_on: str | None = None
    pulse_seconds: float = 0.0
    pulse_probability: float = 1.0
    model: str = MODEL_CHAIN
    trigger_rate: float = 1.5
    hold_seconds: float = 45.0
    blind_seconds: float = 15.0
    release_seconds: float = 30.0
    phantoms_per_hour: float = 0.0
    sleeper_dropouts_per_hour: float = 0.0
    extra_states: tuple[str, ...] = ()

    @property
    def is_numeric(self) -> bool:
        """Whether this channel produces numeric readings rather than states."""
        return self.numeric is not None

    def p_active(self, awake: int, asleep: int) -> float:
        """Target P(active) with this many people present.

        Each person awake is another chance to trip the sensor, so two
        people in a room keep a PIR busier than one. A room of sleepers is
        nearly still.

        Args:
            awake: People there and awake.
            asleep: People there and asleep.

        Returns:
            The stationary probability for the sensor's chain.
        """
        if awake == 1:
            return self.p_active_occupied
        if awake > 1:
            return 1.0 - (1.0 - self.p_active_occupied) ** awake
        if asleep > 0 and self.p_active_asleep is not None:
            return self.p_active_asleep
        return self.p_active_empty


# The channels a profile can ask for. Deliberately a useful subset rather than
# every InputType: one channel per distinct behaviour the pipeline treats
# differently (ground truth, session-shaped, transient, numeric).
CHANNELS: dict[str, ChannelSpec] = {
    "motion": ChannelSpec(
        conf_key=CONF_MOTION_SENSORS,
        input_type=InputType.MOTION,
        domain="binary_sensor",
        device_class="motion",
        model=MODEL_PIR,
        # Someone is moving about for about half the time they are in a
        # room, in bouts of a few minutes; with more people awake, more.
        p_active_occupied=0.55,
        # A pet or a sunbeam now and then.
        p_active_empty=0.005,
        mean_active_minutes=3.0,
        # Rolling over in bed now and then.
        p_active_asleep=0.03,
        pulse_on=PULSE_ENTRY,
        pulse_probability=0.97,
        trigger_rate=1.5,
        hold_seconds=45.0,
        blind_seconds=15.0,
    ),
    # A 60 GHz presence sensor: sees people sitting still and sleepers
    # breathing, clears half a minute after the room empties, and has the
    # odd phantom (a fan, a curtain) and the odd dropout on a sleeper.
    "mmwave": ChannelSpec(
        conf_key=CONF_MOTION_SENSORS,
        input_type=InputType.MOTION,
        domain="binary_sensor",
        device_class="occupancy",
        model=MODEL_MMWAVE,
        release_seconds=30.0,
        phantoms_per_hour=0.15,
        sleeper_dropouts_per_hour=0.3,
    ),
    # The same sensor with a long unoccupied delay, as users set to stop
    # lights going off on them: it holds a room for ten minutes after it
    # empties (#697).
    "mmwave_slow": ChannelSpec(
        conf_key=CONF_MOTION_SENSORS,
        input_type=InputType.MOTION,
        domain="binary_sensor",
        device_class="occupancy",
        model=MODEL_MMWAVE,
        release_seconds=600.0,
        phantoms_per_hour=0.15,
        sleeper_dropouts_per_hour=0.3,
    ),
    "media": ChannelSpec(
        conf_key=CONF_MEDIA_DEVICES,
        input_type=InputType.MEDIA,
        domain="media_player",
        active_states=("playing", "paused"),
        idle_state="off",
        model=MODEL_MEDIA,
        p_active_occupied=0.35,
        p_active_empty=0.02,
        mean_active_minutes=50.0,
        # Falling asleep to something.
        p_active_asleep=0.05,
    ),
    "appliance": ChannelSpec(
        conf_key=CONF_APPLIANCES,
        input_type=InputType.APPLIANCE,
        domain="binary_sensor",
        device_class="power",
        model=MODEL_APPLIANCE,
        p_active_occupied=0.3,
        p_active_empty=0.06,
        mean_active_minutes=25.0,
    ),
    "door": ChannelSpec(
        conf_key=CONF_DOOR_SENSORS,
        input_type=InputType.DOOR,
        domain="binary_sensor",
        device_class="door",
        # With a household, where the door rests (history._door_runs);
        # without, a chain.
        model=MODEL_DOOR,
        p_active_occupied=0.12,
        p_active_empty=0.04,
        mean_active_minutes=1.5,
        pulse_on=PULSE_CROSSING,
        pulse_seconds=25.0,
        pulse_probability=0.6,
    ),
    "window": ChannelSpec(
        conf_key=CONF_WINDOW_SENSORS,
        input_type=InputType.WINDOW,
        domain="binary_sensor",
        device_class="window",
        p_active_occupied=0.1,
        p_active_empty=0.08,
        mean_active_minutes=45.0,
    ),
    # The escape hatch for entities no typed section accepts: a plain
    # ``binary_sensor`` with no device class, which every typed binary
    # channel filters out. Left on the default active state ("on") so the
    # seeds exercise the shipped default rather than an override.
    "custom_binary": ChannelSpec(
        conf_key=CONF_CUSTOM_BINARY_SENSORS,
        input_type=InputType.CUSTOM_BINARY,
        domain="binary_sensor",
        p_active_occupied=0.45,
        p_active_empty=0.03,
        mean_active_minutes=35.0,
    ),
    # The numeric half of the same escape hatch: an unclassed count that
    # straddles the shipped default active range of [1.0, 1000000], so an
    # empty area reads below 1 and an occupied one above it.
    "custom_numeric": ChannelSpec(
        conf_key=CONF_CUSTOM_NUMERIC_SENSORS,
        input_type=InputType.CUSTOM_NUMERIC,
        domain="sensor",
        numeric=NumericModel(empty_mean=0.2, occupied_mean=3.1, sd=0.5),
    ),
    "temperature": ChannelSpec(
        conf_key=CONF_TEMPERATURE_SENSORS,
        input_type=InputType.TEMPERATURE,
        domain="sensor",
        device_class="temperature",
        unit="°C",
        model=MODEL_TEMPERATURE,
        numeric=NumericModel(
            empty_mean=20.4, occupied_mean=21.6, sd=0.3, minimum=0.0, maximum=40.0
        ),
    ),
    "humidity": ChannelSpec(
        conf_key=CONF_HUMIDITY_SENSORS,
        input_type=InputType.HUMIDITY,
        domain="sensor",
        device_class="humidity",
        unit="%",
        model=MODEL_HUMIDITY,
        numeric=NumericModel(
            empty_mean=45.0, occupied_mean=52.0, sd=2.0, minimum=0.0, maximum=100.0
        ),
    ),
    "illuminance": ChannelSpec(
        conf_key=CONF_ILLUMINANCE_SENSORS,
        input_type=InputType.ILLUMINANCE,
        domain="sensor",
        device_class="illuminance",
        unit="lx",
        model=MODEL_LIGHT,
        numeric=NumericModel(
            empty_mean=6.0,
            occupied_mean=120.0,
            sd=25.0,
            decimals=0,
            awake_only=True,
            minimum=0.0,
            maximum=5000.0,
        ),
    ),
    "co2": ChannelSpec(
        conf_key=CONF_CO2_SENSORS,
        input_type=InputType.CO2,
        domain="sensor",
        device_class="carbon_dioxide",
        unit="ppm",
        model=MODEL_CO2,
        numeric=NumericModel(
            empty_mean=450.0,
            occupied_mean=720.0,
            sd=45.0,
            decimals=0,
            minimum=300.0,
            maximum=5000.0,
        ),
    ),
    # A smart lock on the front door: unlocked while someone is home and up
    # in the day, locked overnight and whenever the house empties, and
    # unlocked for a moment at every coming and going.
    "lock": ChannelSpec(
        conf_key=CONF_LOCK_SENSORS,
        input_type=InputType.LOCK,
        domain="lock",
        active_states=("unlocked",),
        idle_state="locked",
        model=MODEL_LOCK,
        p_active_occupied=0.4,
        p_active_empty=0.02,
        mean_active_minutes=30.0,
    ),
    # Motorised blinds: opened once someone is up, closed when someone goes
    # up for the night (bedroom) or at dusk (anywhere else). Moving takes
    # twenty seconds, which is all the integration counts.
    "cover": ChannelSpec(
        conf_key=CONF_COVER_SENSORS,
        input_type=InputType.COVER,
        domain="cover",
        active_states=("opening", "closing"),
        idle_state="closed",
        extra_states=("open",),
        model=MODEL_COVER,
        p_active_occupied=0.02,
        p_active_empty=0.001,
        mean_active_minutes=0.4,
    ),
    # A wall switch for the lights, pressed on the way in after dark.
    "button": ChannelSpec(
        conf_key=CONF_BUTTON_SENSORS,
        input_type=InputType.BUTTON,
        domain="event",
        model=MODEL_BUTTON,
        p_active_occupied=0.02,
        p_active_empty=0.0,
        mean_active_minutes=0.02,
        pulse_probability=0.6,
    ),
    # A smart plug under a desk: a PC drawing around 110 W while in use,
    # 2.5 W on standby, sometimes left on. Reported as it changes, as a
    # plug does, rather than on a clock.
    "power": ChannelSpec(
        conf_key=CONF_POWER_SENSORS,
        input_type=InputType.POWER,
        domain="sensor",
        device_class="power",
        unit="W",
        model=MODEL_POWER,
        p_active_occupied=0.85,
        p_active_empty=0.03,
        p_active_asleep=0.05,
        mean_active_minutes=40.0,
        numeric=NumericModel(empty_mean=2.5, occupied_mean=110.0, sd=20.0),
    ),
    # A Wi-Fi access point's connected clients: the phones within its
    # reach (one downstairs, one up), counted as they come and go.
    "wifi_clients": ChannelSpec(
        conf_key=CONF_WIFI_CLIENTS_SENSORS,
        input_type=InputType.WIFI_CLIENTS,
        domain="sensor",
        model=MODEL_WIFI,
        p_active_occupied=0.9,
        p_active_empty=0.0,
        mean_active_minutes=30.0,
        numeric=NumericModel(
            empty_mean=0.0, occupied_mean=1.0, sd=0.0, decimals=0, maximum=10.0
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class OccupancySpec:
    """A daily occupancy routine, as the fraction of each hour spent occupied.

    History generation turns this into a two-state Markov chain per hour: the
    rate out of "occupied" comes from ``mean_visit_minutes`` and the rate into
    it is solved so the stationary occupancy matches ``hourly``. Visits
    therefore have realistic dwell times while the day still adds up to the
    routine asked for.

    Attributes:
        hourly: 24 occupancy fractions, index 0 = midnight local time.
        mean_visit_minutes: Average length of a single occupied stretch.
        weekend_scale: Multiplier applied to ``hourly`` on Saturday and Sunday.
    """

    hourly: tuple[float, ...]
    mean_visit_minutes: float = 35.0
    weekend_scale: float = 1.0

    def __post_init__(self) -> None:
        """Reject routines that are not a full day of valid fractions."""
        if len(self.hourly) != 24:
            raise ValueError(f"hourly needs 24 values, got {len(self.hourly)}")
        if any(not 0.0 <= value <= 1.0 for value in self.hourly):
            raise ValueError("hourly values must be fractions in [0, 1]")

    def fraction_at(self, hour: int, weekday: int) -> float:
        """Occupancy fraction for an hour, adjusted for the day of week.

        Args:
            hour: Local hour of day, 0-23.
            weekday: Python weekday, 0 = Monday.

        Returns:
            The occupancy fraction, clamped to [0, 1].
        """
        value = self.hourly[hour]
        if weekday >= 5:
            value *= self.weekend_scale
        return min(1.0, max(0.0, value))


def _routine(
    *, night: float, morning: float, day: float, evening: float
) -> tuple[float, ...]:
    """Build an hourly routine from four coarse parts of the day.

    Args:
        night: Fraction for 00:00-06:00.
        morning: Fraction for 06:00-09:00.
        day: Fraction for 09:00-17:00.
        evening: Fraction for 17:00-24:00.

    Returns:
        A 24-value tuple suitable for ``OccupancySpec.hourly``.
    """
    return (
        *(night,) * 6,
        *(morning,) * 3,
        *(day,) * 8,
        *(evening,) * 7,
    )


#: Never active: seeded idle all along, so it reads as never triggered.
FAULT_SILENT = "silent"
#: Unavailable: its entity starts offline (a repair after an hour); turn on
#: its ``<knob>_online`` helper to bring it back.
FAULT_OFFLINE = "offline"
#: Drops off the network now and then: unavailable for half a minute to ten
#: minutes, a couple of times a day (its ``_online`` helper is moved).
FAULT_DROPOUTS = "dropouts"
#: Sticks on for hours every few days, then recovers.
FAULT_STUCK = "stuck"
#: Flaps on and off every few seconds for a few minutes, a couple of times
#: a day (interference, a failing contact).
FAULT_FLAPPING = "flapping"

#: Also comes on by itself at fixed times every day, whoever is home (a TV
#: or radio on a timer): on top of its own use, for ``TIMER_SPANS``. What
#: away mode (#584) is meant to see through in an empty house.
FAULT_TIMER = "timer"
#: The local times a ``FAULT_TIMER`` sensor is on each day, as
#: ``(hour, minute, hour, minute)``: mid-morning and early afternoon, when
#: the family's house is often empty on weekdays.
TIMER_SPANS: tuple[tuple[int, int, int, int], ...] = ((9, 30, 11, 0), (13, 30, 15, 0))

#: Faults whose sensor needs an availability switch.
FAULTS_WITH_ONLINE = frozenset({FAULT_OFFLINE, FAULT_DROPOUTS})


@dataclass(frozen=True, slots=True)
class Fault:
    """A sensor that misbehaves on purpose.

    Attributes:
        channel: Channel name.
        index: 1-based index within the channel.
        kind: One of the ``FAULT_*`` kinds.
    """

    channel: str
    index: int
    kind: str


@dataclass(frozen=True, slots=True)
class AreaSpec:
    """One area in a profile.

    Attributes:
        slug: Identifier used for the HA area id and the mock entity prefix.
        name: Human-readable area name.
        purpose: Area purpose, which sets the decay defaults.
        channels: Channel name to how many sensors of it to create.
        occupancy: The routine synthetic history is generated from when
            the profile has no household. Ignored when it has one: the
            area is then occupied by whoever's place matches its slug.
        adjacent: Slugs of adjacent areas, applied symmetrically.
        threshold: Occupancy threshold as a percentage.
        wasp_enabled: Whether to turn on wasp-in-box for this area.
        faults: Sensors that misbehave on purpose, to raise health issues.
        entrance: The way in and out of the house: with a household, its
            first door sensor is the front door, opening whenever someone
            leaves or comes home rather than as people pass through.
        devices: Sensors that share one physical device, as groups of
            ``"channel:index"`` (``("motion:1", "mmwave:1")`` is a combined
            PIR and mmWave sensor). Every other sensor is its own device.
        wifi_covers: The places whose phones its Wi-Fi access point sees,
            defaulting to the area itself.
        volume_m3: The room's volume, which sets how fast people raise its
            CO2 and humidity.
        appliances: What each of its appliance sensors is, by index
            (``APPLIANCE_*``), with a household; one not named is a chain.
        floor: The floor it is on, a key of ``FLOORS``, or ``None``. The
            integration builds floor-wide sensors from floors.
    """

    slug: str
    name: str
    purpose: str
    channels: dict[str, int]
    occupancy: OccupancySpec | None = None
    adjacent: tuple[str, ...] = ()
    threshold: float = 50.0
    wasp_enabled: bool = False
    faults: tuple[Fault, ...] = ()
    entrance: bool = False
    devices: tuple[tuple[str, ...], ...] = ()
    wifi_covers: tuple[str, ...] = ()
    volume_m3: float = 40.0
    appliances: tuple[str, ...] = ()
    floor: str | None = None

    def device_key(self, channel: str, index: int) -> str:
        """The device a sensor belongs to, as a key unique in the profile.

        Args:
            channel: Channel name.
            index: 1-based index within the channel.

        Returns:
            ``<slug>_device_<n>`` for a shared device, else the sensor's
            own ``<slug>_<channel>_<index>``.
        """
        for number, group in enumerate(self.devices, start=1):
            if f"{channel}:{index}" in group:
                return f"{self.slug}_device_{number}"
        return f"{self.slug}_{channel}_{index}"

    def fault(self, channel: str, index: int) -> str | None:
        """The fault a sensor has, if any.

        Args:
            channel: Channel name.
            index: 1-based index within the channel.

        Returns:
            ``FAULT_SILENT``, ``FAULT_OFFLINE`` or ``None``.
        """
        for fault in self.faults:
            if fault.channel == channel and fault.index == index:
                return fault.kind
        return None


@dataclass(frozen=True, slots=True)
class Profile:
    """A named set of areas to build an instance from.

    Attributes:
        name: Profile name, as passed to ``--profile``.
        description: One-line summary shown by ``scripts/harness profiles``.
        areas: The areas to create.
        household: The people who live there, or ``None`` for one routine
            chain per area.
        away_mode: Point the integration's away-mode option at the
            household's vacation-mode sensor (needs a household).
    """

    name: str
    description: str
    areas: tuple[AreaSpec, ...] = field(default_factory=tuple)
    household: Household | None = None
    away_mode: bool = False

    def __post_init__(self) -> None:
        """Reject areas that have nothing to generate occupancy from."""
        if self.away_mode and self.household is None:
            raise ValueError(f"{self.name}: away_mode needs a household")
        if self.household is None:
            for area in self.areas:
                if area.occupancy is None:
                    raise ValueError(
                        f"{self.name}: {area.slug} needs an occupancy routine "
                        "when the profile has no household"
                    )

    def area(self, slug: str) -> AreaSpec:
        """Return the area with this slug.

        Args:
            slug: The area slug to look up.

        Returns:
            The matching area spec.

        Raises:
            KeyError: If no area in the profile has that slug.
        """
        for area in self.areas:
            if area.slug == slug:
                return area
        raise KeyError(f"{self.name} has no area {slug!r}")


_LIVING_ROOM = AreaSpec(
    slug="living_room",
    name="Living Room",
    purpose="social",
    volume_m3=60.0,
    floor="ground_floor",
    channels={
        "motion": 2,
        # Someone on the sofa for a film: the PIRs go quiet, this doesn't.
        "mmwave": 1,
        "media": 1,
        "appliance": 2,
        "door": 1,
        "custom_binary": 1,
        "custom_numeric": 1,
        "temperature": 1,
        "humidity": 1,
        "illuminance": 1,
        "co2": 1,
        "cover": 1,
        "wifi_clients": 1,
    },
    occupancy=OccupancySpec(
        hourly=_routine(night=0.02, morning=0.25, day=0.2, evening=0.72),
        mean_visit_minutes=75.0,
        weekend_scale=1.4,
    ),
    adjacent=("hallway", "kitchen"),
    # One device with a PIR and an mmWave in it, which the integration
    # counts once.
    devices=(("motion:1", "mmwave:1"),),
    # The downstairs access point.
    wifi_covers=("living_room", "kitchen", "hallway", "study"),
    # A lamp on a smart plug, and the games console.
    appliances=(APPLIANCE_LAMP, APPLIANCE_SCREEN),
)

_KITCHEN = AreaSpec(
    slug="kitchen",
    name="Kitchen",
    purpose="food_prep",
    volume_m3=35.0,
    floor="ground_floor",
    channels={
        "motion": 2,
        "appliance": 3,
        "door": 1,
        "temperature": 1,
        "humidity": 1,
    },
    occupancy=OccupancySpec(
        hourly=_routine(night=0.01, morning=0.45, day=0.15, evening=0.4),
        mean_visit_minutes=20.0,
    ),
    adjacent=("hallway", "living_room"),
    # The dishwasher runs on after dinner, often in an empty kitchen.
    appliances=(APPLIANCE_KETTLE, APPLIANCE_OVEN, APPLIANCE_DISHWASHER),
)

_BATHROOM = AreaSpec(
    slug="bathroom",
    name="Bathroom",
    purpose="bathroom",
    volume_m3=12.0,
    floor="first_floor",
    # mmWave sees through the shower screen that blinds the PIR (#676).
    channels={"motion": 1, "mmwave": 1, "door": 1, "humidity": 1},
    occupancy=OccupancySpec(
        hourly=_routine(night=0.02, morning=0.3, day=0.06, evening=0.18),
        mean_visit_minutes=11.0,
    ),
    adjacent=("hallway",),
    wasp_enabled=True,
)

_BEDROOM = AreaSpec(
    slug="bedroom",
    name="Bedroom",
    purpose="sleeping",
    volume_m3=32.0,
    floor="first_floor",
    # mmWave sees sleepers the PIR can't (#734); the children's rooms have
    # PIRs only, as most homes' do.
    channels={
        "motion": 1,
        "mmwave": 1,
        "media": 1,
        "door": 1,
        "window": 1,
        "temperature": 1,
        "cover": 1,
    },
    occupancy=OccupancySpec(
        hourly=(
            *(0.95,) * 6,
            0.6,
            0.2,
            0.05,
            *(0.03,) * 8,
            *(0.05,) * 4,
            0.3,
            0.8,
            0.92,
        ),
        mean_visit_minutes=240.0,
    ),
    adjacent=("hallway",),
)

_HALLWAY = AreaSpec(
    slug="hallway",
    name="Hallway",
    purpose="passageway",
    volume_m3=30.0,
    floor="ground_floor",
    # The front door (door 1) and its smart lock, a back door, and the
    # landing light switch.
    channels={"motion": 1, "door": 2, "lock": 1, "button": 1},
    occupancy=OccupancySpec(
        hourly=_routine(night=0.01, morning=0.12, day=0.05, evening=0.12),
        mean_visit_minutes=3.0,
    ),
    adjacent=("living_room", "kitchen", "bathroom", "bedroom"),
    entrance=True,
)

# The family's own rooms, which the five-area house has no sensors in.
_SMALL_BEDROOM = AreaSpec(
    slug="small_bedroom",
    name="Small Bedroom",
    purpose="sleeping",
    volume_m3=20.0,
    floor="first_floor",
    channels={"motion": 1, "door": 1, "temperature": 1},
    adjacent=("hallway",),
)

_BACK_BEDROOM = AreaSpec(
    slug="back_bedroom",
    name="Back Bedroom",
    purpose="sleeping",
    volume_m3=25.0,
    floor="first_floor",
    channels={"motion": 1, "media": 1, "door": 1, "co2": 1},
    adjacent=("hallway",),
)

_LOFT_ROOM = AreaSpec(
    slug="loft_room",
    name="Loft Room",
    purpose="sleeping",
    volume_m3=35.0,
    floor="loft",
    channels={
        "motion": 1,
        "media": 1,
        "appliance": 1,
        "door": 1,
        "co2": 1,
        "power": 1,
        "wifi_clients": 1,
    },
    adjacent=("hallway",),
    # The upstairs access point, in the loft.
    wifi_covers=("loft_room", "bedroom", "small_bedroom", "back_bedroom", "bathroom"),
    appliances=(APPLIANCE_SCREEN,),
)

_STUDY = AreaSpec(
    slug="study",
    name="Study",
    purpose="working",
    volume_m3=18.0,
    floor="ground_floor",
    # Someone at a desk barely moves; the mmWave's long unoccupied delay
    # holds the room ten minutes after they leave (#697).
    channels={
        "motion": 1,
        "mmwave_slow": 1,
        "appliance": 1,
        "door": 1,
        "illuminance": 1,
        "power": 1,
    },
    adjacent=("hallway",),
    appliances=(APPLIANCE_SCREEN,),
)

# The couple's house (household.COUPLE): laid out and fitted out unlike the
# family's, so what is learned in one can be tested in the other. Two
# passageways, an open-plan room, an en suite reached only through the
# bedroom, a guest room that's nearly always empty, and a different mix of
# sensors: no mmWave downstairs, a PIR-only master bedroom with a day
# sleeper in it, and an mmWave-only en suite.
_COUPLE_AREAS = (
    AreaSpec(
        slug="hall",
        name="Hall",
        purpose="passageway",
        volume_m3=20.0,
        floor="ground_floor",
        channels={"motion": 1, "door": 1},
        adjacent=("living_kitchen", "wc", "landing"),
        entrance=True,
    ),
    AreaSpec(
        slug="living_kitchen",
        name="Living Kitchen",
        purpose="social",
        volume_m3=90.0,
        floor="ground_floor",
        channels={"motion": 2, "media": 1, "appliance": 3, "door": 1, "temperature": 1},
        adjacent=("hall",),
        appliances=(APPLIANCE_KETTLE, APPLIANCE_OVEN, APPLIANCE_DISHWASHER),
    ),
    AreaSpec(
        slug="wc",
        name="WC",
        purpose="bathroom",
        volume_m3=4.0,
        floor="ground_floor",
        channels={"motion": 1, "door": 1},
        adjacent=("hall",),
    ),
    AreaSpec(
        slug="landing",
        name="Landing",
        purpose="passageway",
        volume_m3=15.0,
        floor="first_floor",
        channels={"motion": 1},
        adjacent=("hall", "bedroom", "office", "guest_room"),
    ),
    AreaSpec(
        slug="bedroom",
        name="Bedroom",
        purpose="sleeping",
        volume_m3=36.0,
        floor="first_floor",
        channels={"motion": 1, "media": 1, "door": 1, "temperature": 1},
        adjacent=("landing", "ensuite"),
    ),
    AreaSpec(
        slug="ensuite",
        name="En Suite",
        purpose="bathroom",
        volume_m3=8.0,
        floor="first_floor",
        # Presence only: the PIR was moved out when it kept missing showers.
        channels={"mmwave": 1, "door": 1, "humidity": 1},
        adjacent=("bedroom",),
    ),
    AreaSpec(
        slug="office",
        name="Office",
        purpose="working",
        volume_m3=16.0,
        floor="first_floor",
        channels={"motion": 1, "mmwave": 1, "appliance": 1, "door": 1, "power": 1},
        adjacent=("landing",),
        devices=(("motion:1", "mmwave:1"),),
        appliances=(APPLIANCE_SCREEN,),
    ),
    AreaSpec(
        slug="guest_room",
        name="Guest Room",
        purpose="sleeping",
        volume_m3=22.0,
        floor="first_floor",
        channels={"motion": 1, "door": 1},
        adjacent=("landing",),
    ),
)

_FAMILY_HALLWAY = replace(
    _HALLWAY,
    adjacent=(
        "living_room",
        "kitchen",
        "bathroom",
        "bedroom",
        "small_bedroom",
        "back_bedroom",
        "loft_room",
        "study",
    ),
)


PROFILES: dict[str, Profile] = {
    "minimal": Profile(
        name="minimal",
        description="One social area with motion only -- fastest to boot.",
        areas=(
            AreaSpec(
                slug="living_room",
                name="Living Room",
                purpose="social",
                channels={"motion": 1},
                occupancy=OccupancySpec(
                    hourly=_routine(night=0.02, morning=0.25, day=0.2, evening=0.7),
                    mean_visit_minutes=60.0,
                ),
            ),
        ),
    ),
    "single": Profile(
        name="single",
        description="One area with every channel -- for sensor-group and preview work.",
        areas=(_LIVING_ROOM,),
    ),
    "house": Profile(
        name="house",
        description=(
            "Five adjacent areas covering every purpose, lived in by a family "
            "of five -- the default."
        ),
        areas=(_LIVING_ROOM, _KITCHEN, _BATHROOM, _BEDROOM, _HALLWAY),
        household=FAMILY,
    ),
    # The house with a real home's rough edges, for the Occupancy page:
    # health issues to list. Kept apart from "house" so verify and the
    # upgrade tests keep their clean baseline.
    "showcase": Profile(
        name="showcase",
        description=(
            "The house with faulty sensors (silent, offline, dropping out, "
            "stuck on, flapping) -- for the Occupancy page. Pair with "
            "--days 30 and simulate."
        ),
        areas=(
            replace(_LIVING_ROOM, faults=(Fault("appliance", 2, FAULT_STUCK),)),
            replace(_KITCHEN, faults=(Fault("motion", 2, FAULT_DROPOUTS),)),
            replace(_BATHROOM, faults=(Fault("door", 1, FAULT_FLAPPING),)),
            replace(_BEDROOM, faults=(Fault("window", 1, FAULT_OFFLINE),)),
            replace(_HALLWAY, faults=(Fault("door", 2, FAULT_SILENT),)),
        ),
        household=FAMILY,
    ),
    # Every room the family uses, and vacation mode wired to away mode, so
    # the children's rooms, the study and the away-mode shadow have data.
    "family": Profile(
        name="family",
        description=(
            "Nine areas, one per room the family of five uses, with away mode "
            "on the household's vacation switch."
        ),
        areas=(
            # The TV comes on by itself twice a day, home or not, so away
            # mode (#584) has an empty house to see through.
            replace(_LIVING_ROOM, faults=(Fault("media", 1, FAULT_TIMER),)),
            # Every real home has a Zigbee sensor that drops out, and an
            # appliance that sticks on now and then (the dishwasher).
            replace(
                _KITCHEN,
                faults=(
                    Fault("motion", 2, FAULT_DROPOUTS),
                    Fault("appliance", 3, FAULT_STUCK),
                ),
            ),
            _BATHROOM,
            _BEDROOM,
            _FAMILY_HALLWAY,
            _SMALL_BEDROOM,
            _BACK_BEDROOM,
            _LOFT_ROOM,
            _STUDY,
        ),
        household=FAMILY,
        away_mode=True,
    ),
    "couple": Profile(
        name="couple",
        description=(
            "A second home: a nurse on rotating day and night shifts, a "
            "partner working from home and a dog, over eight rooms on two "
            "floors with a different sensor mix."
        ),
        areas=_COUPLE_AREAS,
        household=COUPLE,
    ),
}

# The same family with no sleep trackers configured, the common case
# (#734): in the PIR-only bedrooms a sleeper is seen only when they move.
PROFILES["family-nosleep"] = replace(
    PROFILES["family"],
    name="family-nosleep",
    description="The family profile with nobody's sleep tracked.",
    household=replace(
        FAMILY,
        people=tuple(replace(person, sleep_sensor=None) for person in FAMILY.people),
    ),
)
PROFILES["couple-nosleep"] = replace(
    PROFILES["couple"],
    name="couple-nosleep",
    description="The couple profile with nobody's sleep tracked.",
    household=replace(
        COUPLE,
        people=tuple(replace(person, sleep_sensor=None) for person in COUPLE.people),
    ),
)

DEFAULT_PROFILE = "house"


def get_profile(name: str) -> Profile:
    """Look up a profile by name.

    Args:
        name: Profile name.

    Returns:
        The matching profile.

    Raises:
        SystemExit: If the name is not a known profile, with the list of
            names that are.
    """
    try:
        return PROFILES[name]
    except KeyError:
        known = ", ".join(sorted(PROFILES))
        raise SystemExit(f"unknown profile {name!r}; available: {known}") from None


def entity_id(area: AreaSpec, channel: str, index: int) -> str:
    """Entity id of one mock sensor.

    Args:
        area: The area the sensor belongs to.
        channel: Channel name, a key of ``CHANNELS``.
        index: 1-based index within the channel.

    Returns:
        The full entity id, e.g. ``binary_sensor.living_room_motion_1``.
    """
    spec = CHANNELS[channel]
    return f"{spec.domain}.{area.slug}_{channel}_{index}"


def area_entities(area: AreaSpec) -> dict[str, list[str]]:
    """Every mock entity of an area, grouped by channel name.

    Args:
        area: The area to enumerate.

    Returns:
        Channel name to the entity ids created for it, in index order.
    """
    return {
        channel: [entity_id(area, channel, i + 1) for i in range(count)]
        for channel, count in area.channels.items()
        if count > 0
    }
