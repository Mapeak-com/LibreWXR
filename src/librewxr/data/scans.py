# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Each region's own radar scans, told apart from the frames that repeat them.

The frame store keeps one frame per ``fetch_interval`` slot, but the sources
behind the regions scan at their own pace (IMS every 5 min, RRQPE and JMA
every 10) and publish with their own delays.  A slot the source has nothing
new for still holds the region: a carry-forward copy, or the same scan
served again because the source answers with its nearest or latest one.
Played frame by frame, those repeats freeze the rain for a slot and then
make it jump.

A region's scans are therefore read from the frames by content: a run of
consecutive frames holding byte-identical rain is one scan, taken at the
first of those frames and still current at the last.  Frames without rain
are never merged - there is nothing to move, and each such frame still says
the region is up to date.
"""
from __future__ import annotations

import hashlib
from bisect import bisect_right
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from librewxr.config import settings
from librewxr.data.coverage import sample_coverage
from librewxr.data.regions import REGIONS

if TYPE_CHECKING:
    from librewxr.data.store import RadarFrame


def rain_fingerprint(data: np.ndarray) -> str | None:
    """A digest of a region array that holds rain, ``None`` for one without.

    Rain is anything at or above the display noise floor, the same threshold
    the tile compositor zeroes below.
    """
    threshold = max(1, int((settings.noise_floor_dbz + 32) * 2))
    contiguous = np.ascontiguousarray(data)
    if not (contiguous >= threshold).any():
        return None
    digest = hashlib.blake2b(memoryview(contiguous).cast("B"), digest_size=16)
    digest.update(f"{contiguous.dtype.str}{contiguous.shape}".encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class RegionScan:
    """One scan of a region: its data and ``rain_fingerprint``, when it first appeared and when it was last repeated.

    Motion is measured from ``time``, while ``last_seen`` is what keeps it on
    screen - rain that does not change, such as ground clutter on a dry day,
    stays current for as long as the source keeps sending it.
    """

    time: int
    last_seen: int
    data: np.ndarray
    fingerprint: str | None


@dataclass(frozen=True)
class RegionMoment:
    """What a region shows at a moment: ``fraction`` of the way from ``before`` to ``after``.

    ``after`` is ``None`` when the moment is past the region's latest scan,
    which is then held as it is.
    """

    before: RegionScan
    after: RegionScan | None
    fraction: float


def find_region_scans(frames: list[RadarFrame]) -> dict[str, list[RegionScan]]:
    """The scans of every region in the frames, oldest first."""
    scans: dict[str, list[RegionScan]] = {}
    last_fingerprint: dict[str, str | None] = {}
    for frame in sorted(frames, key=lambda f: f.timestamp):
        for name, data in frame.regions.items():
            fingerprint = frame.fingerprints.get(name)
            region_scans = scans.setdefault(name, [])
            if fingerprint is not None and region_scans and last_fingerprint.get(name) == fingerprint:
                region_scans[-1] = replace(region_scans[-1], last_seen=frame.timestamp)
                continue
            region_scans.append(
                RegionScan(time=frame.timestamp, last_seen=frame.timestamp, data=data, fingerprint=fingerprint),
            )
            last_fingerprint[name] = fingerprint
    return scans


def region_moment(scans: list[RegionScan], timestamp: int, max_gap: int) -> RegionMoment | None:
    """The region's scans around ``timestamp``.

    Two scans up to ``max_gap`` apart are bridged, and a scan with no newer
    one in reach is held for up to ``max_gap`` after it was last seen.
    Further than that from any scan the region has nothing to show, which
    is ``None``.
    """
    index = bisect_right([scan.time for scan in scans], timestamp)
    if index == 0:
        return None
    before = scans[index - 1]
    after = scans[index] if index < len(scans) else None
    if before.time == timestamp:
        return RegionMoment(before=before, after=None, fraction=0.0)
    if after is not None and after.time - before.time <= max_gap:
        return RegionMoment(before=before, after=after, fraction=(timestamp - before.time) / (after.time - before.time))
    if timestamp - before.last_seen <= max_gap:
        return RegionMoment(before=before, after=None, fraction=0.0)
    return None


def region_at(scans: dict[str, list[RegionScan]], lat: float, lon: float, enabled: list[str] | None) -> str | None:
    """The region that draws the rain at a point.

    That is the finest region with scans whose coverage holds the point, the
    same priority the tile compositor claims pixels by, or else the coarsest
    one whose bounds do.
    """
    names = enabled if enabled is not None else list(REGIONS)
    candidates = sorted(
        (
            REGIONS[name] for name in names
            if name in REGIONS and scans.get(name)
            and REGIONS[name].west <= lon <= REGIONS[name].east
            and REGIONS[name].south <= lat <= REGIONS[name].north
        ),
        key=lambda region: region.pixel_size,
    )
    if not candidates:
        return None
    point_lat, point_lon = np.array([[lat]]), np.array([[lon]])
    owner = next(
        (region for region in candidates if sample_coverage(region.name, point_lat, point_lon)[0, 0]),
        candidates[-1],
    )
    return owner.name


def latest_change(area_scans: list[RegionScan], max_gap: int) -> int:
    """When the rain over an area last changed, where a client ends its animation of that area.

    A new scan of a region can repeat the previous one over an area - RRQPE
    blends satellites, and the one over that area may not have refreshed -
    and playing on to it would freeze the rain.  Rain that has not changed
    for longer than ``max_gap`` is taken as static, such as ground clutter on
    a dry day, and is current as of the last scan that still shows it.
    """
    last = area_scans[-1]
    return last.time if last.last_seen - last.time <= max_gap else last.last_seen
