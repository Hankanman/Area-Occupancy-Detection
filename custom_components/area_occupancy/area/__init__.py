"""Area module for Area Occupancy Detection.

This module contains the Area class, which represents an individual
device area in the multi-area architecture, the AllAreas and FloorAreas
classes for aggregating data across areas, and Zones, which holds those.
"""

from .all_areas import AllAreas, FloorAreas
from .area import Area, AreaDeviceHandle
from .zones import Zones

__all__ = ["AllAreas", "Area", "AreaDeviceHandle", "FloorAreas", "Zones"]
