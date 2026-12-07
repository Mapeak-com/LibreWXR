# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Radar frames between two real frames, moved along the rain's motion.

A cross-fade between two radar frames makes rain fade out in one place and
in at another.  Here the motion of the rain between the two frames is
measured with dense optical flow, both frames are moved towards the
requested moment along it, and only then blended, so the rain travels
instead.  Works on the cached ``TileGeometry`` of each frame, so any colour
scheme can present the result.
"""
from __future__ import annotations

from collections import OrderedDict

import cv2
import numpy as np

from librewxr.tiles.renderer import TileGeometry

# The motion field is smooth, so it is kept at this size per tile and
# scaled up when used - a full-size field would cost 2 MB a tile.
_FLOW_SIZE = 64

# Gaussian sigma (tile pixels of a 512 tile) that turns the raw per-pixel
# flow into the smooth motion of the rain field as a whole.
_FLOW_SMOOTH_PX = 12.0

_FLOW_CACHE_ENTRIES = 1024
_flow_cache: OrderedDict[tuple, np.ndarray] = OrderedDict()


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


def _shift(values: np.ndarray, flow: np.ndarray, amount: float) -> np.ndarray:
    """Sample ``values`` at ``p - amount * flow(p)``: the field moved by ``amount`` of the motion."""
    height, width = values.shape
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    map_x = xs - amount * flow[:, :, 0]
    map_y = ys - amount * flow[:, :, 1]
    return cv2.remap(values.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def interpolate_geometry(before: TileGeometry, after: TileGeometry, fraction: float, flow_key: tuple) -> TileGeometry:
    """The geometry ``fraction`` of the way from ``before`` to ``after``.

    ``flow_key`` identifies the tile and the pair of frames, so the motion
    measured for one in-between moment is reused for the others.  Falls
    back to the nearer frame when the two can not be blended - a frame
    without rain on the tile, or geometries of different padding when the
    regions covering the tile changed between the frames.
    """
    nearer = before if fraction < 0.5 else after
    if before.is_transparent and after.is_transparent:
        return nearer
    if before.is_transparent or after.is_transparent or before.values.shape != after.values.shape:
        return nearer
    flow = _flow_for(flow_key, before.values, after.values)
    moved_before = _shift(before.values, flow, fraction)
    moved_after = _shift(after.values, flow, fraction - 1.0)
    blended = (1.0 - fraction) * moved_before + fraction * moved_after
    values = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return TileGeometry(
        values=values,
        snow_mask=nearer.snow_mask,
        tile_size=nearer.tile_size,
        pad=nearer.pad,
        blur_radius=nearer.blur_radius,
    )


def in_between_timestamps(timestamps: list[int], step: int, max_gap: int) -> list[int]:
    """Every ``step`` between consecutive frames, skipping gaps wider than ``max_gap``."""
    out: list[int] = []
    ordered = sorted(timestamps)
    for before, after in zip(ordered, ordered[1:]):
        if after - before > max_gap:
            continue
        out.extend(range(before + step, after, step))
    return out


def bracketing_frames(timestamps: list[int], timestamp: int, max_gap: int) -> tuple[int, int] | None:
    """The real frames just before and after ``timestamp``, when close enough to blend."""
    before = max((ts for ts in timestamps if ts < timestamp), default=None)
    after = min((ts for ts in timestamps if ts > timestamp), default=None)
    if before is None or after is None or after - before > max_gap:
        return None
    return before, after
