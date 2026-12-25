"""Which Home Assistant device an unmatched Bluetooth row probably is (#1127).

A guess, shown as one. Three rules, each silent unless exactly one device fits:

- A close address (strong): many chips take their Bluetooth and network
  addresses from one block, so only the last byte differs, by a little. An
  ESP32 gives Wi-Fi, its access point, Bluetooth and Ethernet base to base + 3:
  https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/misc_system_api.html
- The same name (strong), ignoring case and spacing, unless every receiver
  hears it only faintly.
- The same maker (weak), for the only such device in the room of the proxy that
  hears the row best, and hears it strongly. Only for an address known to
  stay as it is.

A tie in a strong rule, or strong guesses that disagree, give no guess at all.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from .bermuda_makers import is_chip

Reason = Literal["address", "name", "maker"]

ADDRESS_STEP = 3
"""How far apart two last bytes can be for one chip."""
STRONG_RSSI = -65
"""At or above this a proxy hears something well: a few metres away."""
NAME_RSSI = -80
"""Fainter than this at every proxy, a device with your device's name is as
likely a neighbour's."""


@dataclass(frozen=True, slots=True)
class Device:
    """A device of the registry that a row could be."""

    device_id: str
    name: str | None
    maker: str | None
    area_id: str | None
    network_macs: frozenset[str] = frozenset()
    links: frozenset[str] = frozenset()
    """Every address it is connected by: entries sharing one are one device."""


@dataclass(frozen=True, slots=True)
class Guess:
    """The device a row is probably, and why."""

    device: Device
    reason: Reason

    @property
    def strong(self) -> bool:
        """Whether to say "probably" rather than "could be"."""
        return self.reason != "maker"


def _plain(name: str) -> str:
    return "".join(name.casefold().split())


def _split(address: str) -> tuple[str, int] | None:
    """A MAC address as its first five bytes and its last."""
    if address.count(":") != 5:
        return None
    try:
        return address[:14].lower(), int(address[15:], 16)
    except ValueError:
        return None


class Likely:
    """The registry's devices, indexed once for many rows."""

    def __init__(self, devices: Sequence[Device]) -> None:
        """Gather the entries of each physical device and index them."""
        root = list(range(len(devices)))

        def find(i: int) -> int:
            while root[i] != i:
                root[i] = root[root[i]]
                i = root[i]
            return i

        seen: dict[str, int] = {}
        for i, device in enumerate(devices):
            for link in device.links | device.network_macs:
                root[find(i)] = find(seen.setdefault(link, i))

        members: defaultdict[int, list[Device]] = defaultdict(list)
        for i, device in enumerate(devices):
            members[find(i)].append(device)

        self._shown: dict[int, Device] = {}
        self._blocks: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
        self._names: defaultdict[str, set[int]] = defaultdict(set)
        self._makers: defaultdict[tuple[str, str], set[int]] = defaultdict(set)
        for group, entries in members.items():
            # The entry to show: named, and in a room, if one is.
            entries.sort(key=lambda d: (d.name is None, d.area_id is None, d.device_id))
            self._shown[group] = entries[0]
            areas = {d.area_id for d in entries if d.area_id}
            for device in entries:
                if device.name:
                    self._names[_plain(device.name)].add(group)
                if device.maker:
                    for area in areas:
                        self._makers[area, device.maker.casefold()].add(group)
                for mac in device.network_macs:
                    if parts := _split(mac):
                        self._blocks[parts[0]].append((parts[1], group))

    def _by_address(self, addresses: Iterable[str]) -> set[int]:
        return {
            group
            for address in addresses
            if (parts := _split(address))
            for last, group in self._blocks.get(parts[0], ())
            if abs(last - parts[1]) <= ADDRESS_STEP
        }

    def guess(
        self,
        *,
        addresses: Iterable[str],
        name: str | None,
        maker: str | None,
        area_id: str | None,
        rssi: int | None,
    ) -> Guess | None:
        """The best guess for one row, or None.

        ``addresses`` are those of the row not known to be random, ``maker`` one
        that is certain, ``area_id`` and ``rssi`` the best receiver's.
        """
        strong: dict[int, Reason] = {}
        near = rssi is not None and rssi >= NAME_RSSI
        rules: tuple[tuple[Reason, set[int]], ...] = (
            ("address", self._by_address(addresses)),
            ("name", self._names.get(_plain(name), set()) if name and near else set()),
        )
        for reason, fits in rules:
            # A tie says nothing, and no weaker rule may name a third.
            if len(fits) > 1:
                return None
            if fits:
                _ = strong.setdefault(next(iter(fits)), reason)
        if strong:
            if len(strong) > 1:
                return None
            ((group, reason),) = strong.items()
            return Guess(self._shown[group], reason)
        if (
            maker is None
            or is_chip(maker)
            or area_id is None
            or rssi is None
            or rssi < STRONG_RSSI
        ):
            return None
        fits = self._makers.get((area_id, maker.casefold()), set())
        return Guess(self._shown[next(iter(fits))], "maker") if len(fits) == 1 else None
