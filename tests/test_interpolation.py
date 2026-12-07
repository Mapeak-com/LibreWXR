# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
import numpy as np
import pytest

pytestmark = pytest.mark.tiles

from librewxr.tiles.interpolation import bracketing_frames, in_between_timestamps, interpolate_geometry
from librewxr.tiles.renderer import TileGeometry


def blob_geometry(center_x, size=128):
    yy, xx = np.mgrid[0:size, 0:size]
    distance = np.hypot(xx - center_x, yy - size / 2)
    values = np.where(distance < 14, 160 - distance * 3, 0).astype(np.uint8)
    return TileGeometry(values=values, snow_mask=None, tile_size=size, pad=0, blur_radius=0.0)


def centroid_x(values):
    weights = values.astype(np.float64)
    return float((weights * np.arange(values.shape[1])[None, :]).sum() / weights.sum())


class TestTimestamps:
    def test_in_between_fills_each_gap(self):
        assert in_between_timestamps([0, 300, 600], 60, 600) == [60, 120, 180, 240, 360, 420, 480, 540]

    def test_wide_gaps_are_not_bridged(self):
        assert in_between_timestamps([0, 300, 1500], 60, 600) == [60, 120, 180, 240]

    def test_bracketing(self):
        assert bracketing_frames([0, 300, 600], 420, 600) == (300, 600)
        assert bracketing_frames([0, 300, 600], 700, 600) is None
        assert bracketing_frames([0, 1500], 600, 600) is None


class TestInterpolateGeometry:
    def test_rain_moves_instead_of_fading(self):
        before, after = blob_geometry(44), blob_geometry(64)
        middle = interpolate_geometry(before, after, 0.5, ("test-move",))
        assert centroid_x(middle.values) == pytest.approx(54, abs=3)
        assert middle.values.max() > 0.8 * before.values.max()

    def test_ends_match_the_real_frames(self):
        before, after = blob_geometry(44), blob_geometry(64)
        start = interpolate_geometry(before, after, 0.0, ("test-ends",))
        assert centroid_x(start.values) == pytest.approx(44, abs=1)

    def test_falls_back_to_the_nearer_frame_without_rain_on_one_side(self):
        before = blob_geometry(44)
        empty = TileGeometry.transparent(128)
        assert interpolate_geometry(before, empty, 0.2, ("test-empty",)) is before
        assert interpolate_geometry(before, empty, 0.8, ("test-empty",)) is empty
