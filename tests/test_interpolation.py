# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
import numpy as np
import pytest

pytestmark = pytest.mark.tiles

from librewxr.data.regions import REGIONS, RegionDef
from librewxr.data.scans import RegionMoment, RegionScan, rain_fingerprint
from librewxr.tiles.coordinates import COMPOSITE_HEIGHT, COMPOSITE_WIDTH, tile_pixel_latlons
from librewxr.tiles.interpolation import interpolate_geometry, region_fractions, regular_timestamps, tile_scans
from librewxr.tiles.renderer import TileGeometry


def blob_geometry(center_x, size=128):
    yy, xx = np.mgrid[0:size, 0:size]
    distance = np.hypot(xx - center_x, yy - size / 2)
    values = np.where(distance < 14, 160 - distance * 3, 0).astype(np.uint8)
    return TileGeometry(values=values, snow_mask=None, tile_size=size, pad=0, blur_radius=0.0)


def centroid_x(values):
    weights = values.astype(np.float64)
    return float((weights * np.arange(values.shape[1])[None, :]).sum() / weights.sum())


def uniform(fraction, size=128):
    return np.full((size, size), fraction, dtype=np.float32)


def moment(fraction):
    scan = RegionScan(time=0, last_seen=0, data=np.zeros((1, 1), dtype=np.uint8), fingerprint=None)
    return RegionMoment(before=scan, after=scan, fraction=fraction)


def region(name, west, east, south, north, pixel_size):
    return RegionDef(name=name, west=west, east=east, south=south, north=north, pixel_size=pixel_size, group="TEST")


class TestRegularTimestamps:
    def test_whole_steps_between_the_ends(self):
        assert regular_timestamps(30, 300, 60) == [60, 120, 180, 240, 300]

    def test_single_moment(self):
        assert regular_timestamps(600, 600, 60) == [600]


class TestInterpolateGeometry:
    def test_rain_moves_instead_of_fading(self):
        before, after = blob_geometry(44), blob_geometry(64)
        middle = interpolate_geometry(before, after, uniform(0.5), ("test-move",))
        assert centroid_x(middle.values) == pytest.approx(54, abs=3)
        assert middle.values.max() > 0.8 * before.values.max()

    def test_ends_match_the_scans(self):
        before, after = blob_geometry(44), blob_geometry(64)
        start = interpolate_geometry(before, after, uniform(0.0), ("test-ends",))
        assert centroid_x(start.values) == pytest.approx(44, abs=1)

    def test_each_pixel_moves_by_its_own_share(self):
        before, after = blob_geometry(44), blob_geometry(64)
        fractions = uniform(0.0)
        fractions[:, 64:] = 1.0
        mixed = interpolate_geometry(before, after, fractions, ("test-mixed",))
        held = interpolate_geometry(before, after, uniform(0.0), ("test-mixed",))
        assert np.array_equal(mixed.values[:, :40], held.values[:, :40])

    def test_rain_on_one_side_only_fades(self):
        before = blob_geometry(44)
        empty = TileGeometry.transparent(128)
        faded = interpolate_geometry(before, empty, uniform(0.5), ("test-empty",))
        assert centroid_x(faded.values) == pytest.approx(44, abs=1)
        assert faded.values.max() == pytest.approx(before.values.max() / 2, abs=1)

    def test_both_sides_without_rain(self):
        empty = TileGeometry.transparent(128)
        assert interpolate_geometry(empty, empty, uniform(0.5), ("test-none",)) is empty


class TestRegionFractions:
    def test_one_share_for_the_whole_tile(self):
        regions = [region("FINE", -180, 180, -85, 85, 0.01), region("COARSE", -180, 180, -85, 85, 0.1)]
        fractions = region_fractions(regions, {"FINE": moment(0.3), "COARSE": moment(0.3)}, 2, 1, 1, 256, 0)
        assert fractions.shape == (256, 256)
        assert np.all(fractions == pytest.approx(0.3))

    def test_pixels_take_the_share_of_the_region_covering_them(self):
        lats, lons = tile_pixel_latlons(5, 19, 13, 256)
        israel = pixel_at(lats, lons, 31.5, 34.9)
        saudi_arabia = pixel_at(lats, lons, 25.0, 44.0)
        regions = [REGIONS["ILCOMP"], REGIONS["RRQPE"]]
        fractions = region_fractions(regions, {"ILCOMP": moment(0.2), "RRQPE": moment(0.7)}, 5, 19, 13, 256, 0)
        assert fractions[israel] == pytest.approx(0.2)
        assert fractions[saudi_arabia] == pytest.approx(0.7)


class TestTileScans:
    def test_a_scan_new_only_elsewhere_repeats_over_the_tile(self):
        first = composite(east_column=1000)
        elsewhere = composite(east_column=1100)
        moved = composite(east_column=1100, blob_column=6100)
        scans = [scan(0, first), scan(600, elsewhere), scan(1200, moved)]
        assert [s.time for s in tile_scans(REGIONS["USCOMP"], scans, 4, 3, 6)] == [0, 1200]
        assert [s.time for s in tile_scans(REGIONS["USCOMP"], scans, 4, 2, 5)] == [0, 600]

    def test_a_repeating_scan_is_last_seen_at_its_last_repeat(self):
        scans = [scan(0, composite(1000)), scan(600, composite(1100)), scan(1200, composite(1200))]
        kept = tile_scans(REGIONS["USCOMP"], scans, 4, 3, 6)
        assert [(s.time, s.last_seen) for s in kept] == [(0, 1200)]


def composite(east_column, blob_column=6000):
    data = np.zeros((COMPOSITE_HEIGHT, COMPOSITE_WIDTH), dtype=np.uint8)
    data[2500:2700, blob_column:blob_column + 200] = 128
    data[500:600, east_column:east_column + 100] = 128
    return data


def scan(time, data):
    return RegionScan(time=time, last_seen=time, data=data, fingerprint=rain_fingerprint(data))


def pixel_at(lats, lons, lat, lon):
    return np.unravel_index(np.argmin(np.hypot(lats - lat, lons - lon)), lats.shape)
