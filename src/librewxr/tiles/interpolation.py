# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Radar tiles at any moment, moved along the rain's motion between scans.

A cross-fade between two radar scans makes rain fade out in one place and
in at another.  Here the motion of the rain between the scans is measured
with dense optical flow, both are moved towards the requested moment along
it, and only then blended, so the rain travels instead.  Each region has
scans of its own timing (see data/scans.py), so every pixel is moved by its
own region's share of the way between that region's two scans.  Works on
the cached ``TileGeometry`` of each side, so any colour scheme can present
the result.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import replace

import cv2
import numpy as np

from librewxr.data.coverage import sample_coverage
from librewxr.data.regions import RegionDef
from librewxr.data.scans import RegionMoment, RegionScan, rain_fingerprint
from librewxr.tiles.coordinates import region_pixel_indices, tile_pixel_latlons, tile_pixel_latlons_padded
from librewxr.tiles.renderer import TileGeometry, _gather_clipped

# The motion field is smooth, so it is kept at this size per tile and
# scaled up when used - a full-size field would cost 2 MB a tile.
_FLOW_SIZE = 64

# Gaussian sigma (tile pixels of a 512 tile) that turns the raw per-pixel
# flow into the smooth motion of the rain field as a whole.
_FLOW_SMOOTH_PX = 12.0

_FLOW_CACHE_ENTRIES = 1024
_flow_cache: OrderedDict[tuple, np.ndarray] = OrderedDict()

_TILE_FINGERPRINT_ENTRIES = 65536
_tile_fingerprints: OrderedDict[tuple, str | None] = OrderedDict()
_tile_fingerprints_lock = threading.Lock()


def _measure_flow(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Motion (dx, dy) in pixels that carries ``before`` onto ``after``."""
    flow = cv2.calcOpticalFlowFarneback(
        before, after, None, pyr_scale=0.5, levels=4, winsize=25,
        iterations=3, poly_n=7, poly_sigma=1.5, flags=0,
    )
    sigma = _FLOW_SMOOTH_PX * before.shape[0] / 512.0
    return cv2.GaussianBlur(flow, (0, 0), sigmaX=sigma, sigmaY=sigma)


def _flow_for(key: tuple, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """The full-size motion field of a tile, through a small per-process cache."""
    small = _flow_cache.get(key)
    if small is None:
        flow = _measure_flow(before, after)
        small = cv2.resize(flow, (_FLOW_SIZE, _FLOW_SIZE), interpolation=cv2.INTER_AREA)
        _flow_cache[key] = small
        while len(_flow_cache) > _FLOW_CACHE_ENTRIES:
            _flow_cache.popitem(last=False)
    else:
        _flow_cache.move_to_end(key)
    height, width = before.shape
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def _shift(values: np.ndarray, flow: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """Sample ``values`` at ``p - amount(p) * flow(p)``: the field moved by ``amount`` of the motion."""
    height, width = values.shape
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    map_x = xs - amount * flow[:, :, 0]
    map_y = ys - amount * flow[:, :, 1]
    return cv2.remap(values.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def interpolate_geometry(
    before: TileGeometry, after: TileGeometry, fractions: np.ndarray, flow_key: tuple,
) -> TileGeometry:
    """The geometry each pixel's ``fractions`` of the way from ``before`` to ``after``.

    ``flow_key`` identifies the tile and the pair of compositions, so the
    motion measured for one moment is reused for the others.  Rain that is
    on one side only fades in or out where it is.  Geometries of different
    padding, when the regions covering the tile changed between the sides,
    can not be blended and give the side the tile is mostly nearer to.
    """
    if before.is_transparent and after.is_transparent:
        return before
    if not before.is_transparent and not after.is_transparent and before.values.shape != after.values.shape:
        return before if float(fractions.mean()) < 0.5 else after
    template = after if before.is_transparent else before
    if fractions.shape != template.values.shape:
        fractions = cv2.resize(fractions, template.values.shape[::-1], interpolation=cv2.INTER_NEAREST)
    if before.is_transparent or after.is_transparent:
        before_values = np.zeros_like(template.values) if before.is_transparent else before.values
        after_values = np.zeros_like(template.values) if after.is_transparent else after.values
        blended = (1.0 - fractions) * before_values + fractions * after_values
    else:
        flow = _flow_for(flow_key, before.values, after.values)
        moved_before = _shift(before.values, flow, fractions)
        moved_after = _shift(after.values, flow, fractions - 1.0)
        blended = (1.0 - fractions) * moved_before + fractions * moved_after
    values = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return TileGeometry(
        values=values,
        snow_mask=template.snow_mask,
        tile_size=template.tile_size,
        pad=template.pad,
        blur_radius=template.blur_radius,
    )


def region_fractions(
    regions: list[RegionDef],
    moments: dict[str, RegionMoment],
    z: int, x: int, y: int,
    tile_size: int, pad: int,
) -> np.ndarray:
    """Each tile pixel's share of the way between the scans of the region it belongs to.

    A pixel belongs to the first region, in the compositor's priority
    order, whose coverage holds it - the same rule ``_composite_regions``
    claims pixels by.  Pixels no region covers take the coarsest region's.
    """
    size = tile_size + 2 * pad
    ordered = [region for region in regions if region.name in moments]
    distinct = {moments[region.name].fraction for region in ordered}
    if not ordered:
        return np.zeros((size, size), dtype=np.float32)
    fractions = np.full((size, size), moments[ordered[-1].name].fraction, dtype=np.float32)
    if len(distinct) == 1:
        return fractions
    if pad > 0:
        lats, lons = tile_pixel_latlons_padded(z, x, y, tile_size, pad)
    else:
        lats, lons = tile_pixel_latlons(z, x, y, tile_size)
    claimed = np.zeros((size, size), dtype=bool)
    for region in ordered:
        owned = sample_coverage(region.name, lats, lons) & ~claimed
        fractions[owned] = moments[region.name].fraction
        claimed |= owned
    return fractions


def regular_timestamps(first: int, last: int, step: int) -> list[int]:
    """Every ``step`` seconds from ``first`` to ``last``, on whole multiples of ``step``."""
    start = -(-first // step) * step
    return list(range(start, last + 1, step))


def _tile_fingerprint(region: RegionDef, scan: RegionScan, z: int, x: int, y: int) -> str | None:
    """The ``rain_fingerprint`` of a scan over one tile, through a per-process cache."""
    if scan.fingerprint is None:
        return None
    key = (region.name, scan.time, scan.fingerprint, z, x, y)
    with _tile_fingerprints_lock:
        if key in _tile_fingerprints:
            _tile_fingerprints.move_to_end(key)
            return _tile_fingerprints[key]
    rows, cols = region_pixel_indices(region, z, x, y, 256)
    fingerprint = rain_fingerprint(_gather_clipped(scan.data, rows, cols))
    with _tile_fingerprints_lock:
        _tile_fingerprints[key] = fingerprint
        while len(_tile_fingerprints) > _TILE_FINGERPRINT_ENTRIES:
            _tile_fingerprints.popitem(last=False)
    return fingerprint


def tile_scans(region: RegionDef, scans: list[RegionScan], z: int, x: int, y: int) -> list[RegionScan]:
    """The scans of a region that change what a tile shows, oldest first.

    A composite is not always scanned at one pace across its whole area -
    RRQPE blends satellites that refresh every 10 min with ones that refresh
    less often - so a scan that is new for the region can repeat the
    previous one over a tile.  Each run of scans identical over the tile is
    its first scan, last seen at the run's last, the same rule
    ``find_region_scans`` applies to the whole region.
    """
    kept: list[RegionScan] = []
    last: str | None = None
    for scan in scans:
        fingerprint = _tile_fingerprint(region, scan, z, x, y)
        if fingerprint is not None and kept and fingerprint == last:
            kept[-1] = replace(kept[-1], last_seen=scan.last_seen)
            continue
        kept.append(scan)
        last = fingerprint
    return kept
