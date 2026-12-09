# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Forecast: its steps, the motion measured from scans and from the wind, the
moved rain, and the scans the pipeline writes and the render workers read."""

import numpy as np
import pytest

from librewxr.config import settings
from librewxr.data.forecast import (
    ForecastGenerator,
    ForecastStore,
    forecast_times,
    move_rain,
    radar_motion,
    soften,
    wind_motion,
)
from librewxr.data.regions import REGIONS
from librewxr.data.scans import RegionScan, rain_fingerprint

pytestmark = pytest.mark.forecast

START = 1_796_820_000


def scan(time, data):
    return RegionScan(time=time, last_seen=time, data=data, fingerprint=rain_fingerprint(data))


def blob(shape, column, row=100):
    data = np.zeros(shape, dtype=np.uint8)
    data[row:row + 40, column:column + 40] = 128
    return data


def center_column(data):
    columns = np.nonzero(data >= 100)[1]
    return columns.mean()


class FakeFrameStore:
    def __init__(self, scans):
        self.scans = scans

    def region_scans(self):
        return self.scans


def test_forecast_times_reach_past_the_horizon():
    assert forecast_times(START, START + 900, 300, 600) == [START + offset for offset in range(300, 1501, 300)]


def test_forecast_times_of_a_fresh_scan():
    assert forecast_times(START, START, 300, 600) == [START + 300, START + 600]


def test_radar_motion_follows_the_rain():
    scans = [scan(START + index * 300, blob((256, 256), 60 + index * 6)) for index in range(3)]
    motion_x, motion_y = radar_motion(scans, 1)
    assert motion_x[120, 80] == pytest.approx(6 / 300, rel=0.3)
    assert abs(motion_y[120, 80]) < 0.005


def test_radar_motion_needs_two_scans():
    assert radar_motion([scan(START, blob((64, 64), 10, 10))], 1) is None


def test_move_rain_carries_the_rain_along_the_motion():
    data = blob((256, 256), 60)
    motion_x = np.full((256, 256), 0.02, dtype=np.float32)
    motion_y = np.zeros((256, 256), dtype=np.float32)
    moved = move_rain(data, motion_x, motion_y, 1, 600.0)
    assert center_column(moved) == pytest.approx(center_column(data) + 12, abs=1)


def test_move_rain_reads_a_downscaled_motion():
    data = blob((256, 256), 60)
    motion_x = np.full((64, 64), 0.005, dtype=np.float32)
    motion_y = np.zeros((64, 64), dtype=np.float32)
    moved = move_rain(data, motion_x, motion_y, 4, 600.0)
    assert center_column(moved) == pytest.approx(center_column(data) + 12, abs=1)


def test_move_rain_keeps_a_small_shower():
    data = np.zeros((64, 64), dtype=np.uint8)
    data[30:32, 30:32] = 90
    motion_x = np.full((64, 64), 0.0011, dtype=np.float32)
    motion_y = np.zeros((64, 64), dtype=np.float32)
    moved = move_rain(data, motion_x, motion_y, 1, 600.0)
    assert int((moved >= 84).sum()) == 4


def test_soften_keeps_the_rain_it_blurs():
    data = np.zeros((64, 64), dtype=np.uint8)
    data[30:33, 30:33] = 90
    softened = soften(data, REGIONS["ILCOMP"], 3600.0)
    assert softened[31, 31] < 90
    assert (softened[30:33, 30:33] >= 84).all()


def test_wind_motion_moves_east_with_a_west_wind():
    region = REGIONS["ILCOMP"]
    u = np.full((361, 720), 10.0, dtype=np.float32)
    v = np.zeros((361, 720), dtype=np.float32)
    metadata = {"north": 90.0, "west": -180.0, "resolution": 0.5}
    motion_x, motion_y = wind_motion(region, (metadata, u, v), (64, 64), 4)
    latitude = (region.north + region.south) / 2
    expected = 10.0 / (111_195 * np.cos(np.radians(latitude)) * region.pixel_size) / 4
    assert motion_x[32, 32] == pytest.approx(expected, rel=0.05)
    assert abs(motion_y[32, 32]) < expected * 0.05


def test_generate_writes_steps_the_render_workers_read(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "forecast_sec", 900)
    region = REGIONS["ILCOMP"]
    shape = (region.height, region.width)
    scans = [scan(START + index * 300, blob(shape, 300 + index * 10, 400)) for index in range(3)]
    store = ForecastStore(tmp_path)
    generator = ForecastGenerator(FakeFrameStore({"ILCOMP": scans}), store, None)

    index = generator.generate(now=START + 600)

    steps = index["regions"]["ILCOMP"]["steps"]
    assert [step["time"] for step in steps] == [START + 1200, START + 1800]
    assert index["end"] == START + 1800
    version, end = store.version()
    assert end == START + 1800 and version is not None
    forecast = store.region_steps("ILCOMP")
    assert [step.time for step in forecast] == [START + 1200, START + 1800]
    assert center_column(forecast[1].data) == pytest.approx(center_column(scans[-1].data) + 40, abs=4)


def test_generate_keeps_the_steps_of_an_unchanged_scan(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "forecast_sec", 600)
    region = REGIONS["ILCOMP"]
    shape = (region.height, region.width)
    scans = [scan(START + index * 300, blob(shape, 300 + index * 10, 400)) for index in range(3)]
    store = ForecastStore(tmp_path)
    generator = ForecastGenerator(FakeFrameStore({"ILCOMP": scans}), store, None)
    generator.generate(now=START + 600)
    first_step = store.directory / f"ILCOMP/{START + 600}/{START + 1200}.u8.z"
    written = first_step.stat().st_mtime_ns

    index = generator.generate(now=START + 900)

    assert first_step.stat().st_mtime_ns == written
    assert [step["time"] for step in index["regions"]["ILCOMP"]["steps"]] == [START + 1200, START + 1800]


def test_generate_stores_the_steps_deflated(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "forecast_sec", 600)
    region = REGIONS["ILCOMP"]
    shape = (region.height, region.width)
    scans = [scan(START + index * 300, blob(shape, 300 + index * 10, 400)) for index in range(3)]
    store = ForecastStore(tmp_path)
    ForecastGenerator(FakeFrameStore({"ILCOMP": scans}), store, None).generate(now=START + 600)
    files = list(store.directory.glob("ILCOMP/*/*.u8.z"))
    assert files and all(path.stat().st_size < region.width * region.height / 20 for path in files)


def test_region_steps_of_an_unknown_region(tmp_path):
    assert ForecastStore(tmp_path).region_steps("ILCOMP") == []


def test_generate_skips_a_stale_region(tmp_path):
    region = REGIONS["ILCOMP"]
    scans = [scan(START, blob((region.height, region.width), 300, 400))]
    store = ForecastStore(tmp_path)
    index = ForecastGenerator(FakeFrameStore({"ILCOMP": scans}), store, None).generate(now=START + 7200)
    assert index["regions"] == {}
