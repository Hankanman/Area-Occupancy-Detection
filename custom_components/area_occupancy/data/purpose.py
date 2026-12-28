"""Area purpose definitions for Area Occupancy Detection."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ..const import DEFAULT_PURPOSE


class AreaPurpose(StrEnum):
    """Area purpose types."""

    PASSAGEWAY = "passageway"
    UTILITY = "utility"
    BATHROOM = "bathroom"
    FOOD_PREP = "food_prep"
    EATING = "eating"
    WORKING = "working"
    SOCIAL = "social"
    RELAXING = "relaxing"
    SLEEPING = "sleeping"
    GARAGE = "garage"
    GARDEN = "garden"
    DRIVEWAY = "driveway"


@dataclass(frozen=True)
class Purpose:
    """Area purpose definition with associated decay properties.

    Attributes:
        purpose: Which purpose this is.
        name: Human-readable name.
        description: What kind of room it is.
        half_life: Decay half-life in seconds.
        min_prior: Floor for the learned prior. Transit spaces have
            duration-biased priors that are unrealistically low because people
            don't linger.
        awake_half_life: Shorter half-life used outside the sleep window, so
            the room clears faster after everyone gets up (Sleeping only).
    """

    purpose: AreaPurpose
    name: str
    description: str
    half_life: float
    min_prior: float = 0.0
    awake_half_life: float | None = None

    @staticmethod
    def display_name(purpose: str) -> str:
        """Get the human-readable display name for a purpose value.

        Args:
            purpose: Purpose enum value string.

        Returns:
            Human-readable name (e.g. "Living Room"), or a title-cased
            fallback for unrecognised values.
        """
        try:
            return PURPOSE_DEFINITIONS[AreaPurpose(purpose)].name
        except ValueError, KeyError:
            return purpose.replace("_", " ").title()

    @staticmethod
    def is_purpose_half_life(value: float, purpose: str | None = None) -> bool:
        """Check whether a half-life value matches the purpose's default.

        When ``purpose`` is provided, the value is compared only against that
        purpose's built-in half-life. This is the correct check when deciding
        whether a user-entered override should be normalised to 0 (auto), so
        that switching purpose later picks up the new default.

        When ``purpose`` is ``None``, only the ``0`` sentinel returns True.
        The legacy behaviour of matching against *any* purpose's default was
        removed because it silently overwrote valid custom half-lives that
        happened to equal another purpose's default (see issue #439).

        Args:
            value: Half-life value to check.
            purpose: Purpose string to compare against. Optional.

        Returns:
            True if the value is 0 (auto) or equals the selected purpose's
            built-in half-life.
        """
        if value == 0:
            return True
        try:
            return PURPOSE_DEFINITIONS[AreaPurpose(purpose)].half_life == value
        except ValueError, KeyError:
            return False


# Purpose definitions based on the provided table
PURPOSE_DEFINITIONS: dict[AreaPurpose, Purpose] = {
    AreaPurpose.PASSAGEWAY: Purpose(
        purpose=AreaPurpose.PASSAGEWAY,
        name="Passageway",
        description="Quick walk-through: halls, stair landings, entry vestibules. Motion evidence should disappear almost immediately after the last footstep.",
        half_life=45.0,
        min_prior=0.1,
    ),
    AreaPurpose.DRIVEWAY: Purpose(
        purpose=AreaPurpose.DRIVEWAY,
        name="Driveway",
        description="Parking and vehicle access area. Brief transit for entering/exiting vehicles with occasional short pauses for loading or unloading.",
        half_life=60.0,
        min_prior=0.05,
    ),
    AreaPurpose.UTILITY: Purpose(
        purpose=AreaPurpose.UTILITY,
        name="Utility",
        description="Laundry room, pantry, boot room. Short functional visits (grab the detergent, put on shoes) with little lingering.",
        half_life=90.0,
    ),
    AreaPurpose.GARAGE: Purpose(
        purpose=AreaPurpose.GARAGE,
        name="Garage",
        description="Storage and workshop space. Visits range from quick item retrieval to extended projects; moderate memory accommodates varying activity patterns.",
        half_life=180.0,
    ),
    AreaPurpose.FOOD_PREP: Purpose(
        purpose=AreaPurpose.FOOD_PREP,
        name="Kitchen",
        description="Kitchen work zone around the hob or countertop. Residents step away to the fridge or sink and return; a few minutes of memory prevents flicker.",
        half_life=240.0,
    ),
    AreaPurpose.GARDEN: Purpose(
        purpose=AreaPurpose.GARDEN,
        name="Garden",
        description="Outdoor activity space for gardening, relaxing, or yard work. People may remain still while working or resting; longer memory accounts for sparse motion detection.",
        half_life=360.0,
    ),
    AreaPurpose.BATHROOM: Purpose(
        purpose=AreaPurpose.BATHROOM,
        name="Bathroom",
        description="Showers, baths, getting ready. Motion can be obstructed or minimal; a moderate memory prevents darkness during a shower.",
        half_life=450.0,
    ),
    AreaPurpose.EATING: Purpose(
        purpose=AreaPurpose.EATING,
        name="Dining Room",
        description="Dining table, breakfast bar. Family members usually stay seated 10-20 minutes but may be fairly still between bites.",
        half_life=480.0,
    ),
    AreaPurpose.SOCIAL: Purpose(
        purpose=AreaPurpose.SOCIAL,
        name="Living Room",
        description="Living room, play zone, game area. Conversations or board games create sporadic motion; evidence fades gently to ride out quiet pauses.",
        half_life=520.0,
    ),
    AreaPurpose.WORKING: Purpose(
        purpose=AreaPurpose.WORKING,
        name="Office",
        description='Home office, homework desk. Long seated sessions with occasional trips for coffee or printer; ten-minute half-life avoids premature "vacant".',
        half_life=600.0,
    ),
    AreaPurpose.RELAXING: Purpose(
        purpose=AreaPurpose.RELAXING,
        name="Media Room",
        description='TV lounge, reading nook, music corner. People can remain very still while watching or reading; a quarter-hour memory keeps the room "occupied" through stretches of calm.',
        half_life=620.0,
    ),
    AreaPurpose.SLEEPING: Purpose(
        purpose=AreaPurpose.SLEEPING,
        name="Bedroom",
        description='Bedrooms, nap pods. Motion is scarce; a long half-life prevents false vacancy during deep sleep yet lets the house revert to "empty" within a couple of hours after everyone gets up.',
        half_life=1200.0,
        awake_half_life=620.0,
    ),
}


def get_purpose(value: str | None) -> Purpose:
    """The definition for a purpose value; Living Room for none or unknown."""
    try:
        return PURPOSE_DEFINITIONS[AreaPurpose(value)]
    except ValueError, KeyError:
        return PURPOSE_DEFINITIONS[AreaPurpose.SOCIAL]


def get_purpose_options() -> list[dict[str, str]]:
    """Get purpose options for SelectSelector."""
    return [
        {"value": purpose.purpose.value, "label": purpose.name}
        for purpose in PURPOSE_DEFINITIONS.values()
    ]


def get_default_decay_half_life(purpose: str | None = None) -> float:
    """Get the default decay half-life based on the selected purpose.

    Args:
        purpose: The purpose string value. If None, uses DEFAULT_PURPOSE.

    Returns:
        The half-life value in seconds for the given purpose.
    """
    if purpose is not None:
        try:
            purpose_enum = AreaPurpose(purpose)
            return PURPOSE_DEFINITIONS[purpose_enum].half_life
        except ValueError, KeyError:
            pass
    # Fallback to default purpose half-life
    return PURPOSE_DEFINITIONS[AreaPurpose(DEFAULT_PURPOSE)].half_life
