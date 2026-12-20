# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Wind: forecast step selection, the ECMWF index parsing, the PNG encoding,
the published files and the /v2/wind routes."""

import io
import json

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from librewxr.api import routes
from librewxr.data import wind
from librewxr.data.wind import (
    GRID_HEIGHT,
    GRID_WIDTH,
    PUBLISHED_HEIGHT,
    PUBLISHED_WIDTH,
    STEERING_FIELDS,
    SURFACE_FIELDS,
    WindFetcher,
    WindStore,
    current_hour,
    encode_wind_png,
    forecast_steps,
    grib_url,
    recent_runs,
    wind_byte_ranges,
)

pytestmark = pytest.mark.wind

# 2026-12-09 00:00 UTC
RUN = 1796774400
HOUR = 3600


def test_current_hour_rounds_to_the_nearest_hour():
    assert current_hour(RUN + 29 * 60) == RUN
    assert current_hour(RUN + 31 * 60) == RUN + HOUR


def test_forecast_steps_bracket_the_hour():
    assert forecast_steps(RUN + 13 * HOUR, RUN) == (12, 15, pytest.approx(1 / 3))
    assert forecast_steps(RUN + 12 * HOUR, RUN) == (12, 15, 0.0)


def test_recent_runs_start_at_the_last_run_before_the_hour():
    assert recent_runs(RUN + 13 * HOUR) == [RUN + 12 * HOUR, RUN + 6 * HOUR, RUN, RUN - 6 * HOUR]


def test_grib_url_uses_the_open_data_layout():
    assert grib_url("https://data.ecmwf.int/forecasts/", RUN, 12) == (
        "https://data.ecmwf.int/forecasts/20261209/00z/ifs/0p25/oper/20261209000000-12h-oper-fc.grib2"
    )


INDEX = "\n".join(json.dumps(entry) for entry in [
    {"param": "2t", "_offset": 0, "_length": 10},
    {"param": "10v", "_offset": 200, "_length": 50},
    {"param": "10u", "_offset": 100, "_length": 50},
    {"param": "u", "levelist": "850", "_offset": 300, "_length": 50},
    {"param": "u", "levelist": "700", "_offset": 400, "_length": 50},
    {"param": "v", "levelist": "700", "_offset": 500, "_length": 50},
])


def test_wind_byte_ranges_reads_the_surface_wind_from_the_index():
    assert wind_byte_ranges(INDEX, SURFACE_FIELDS) == [(100, 149), (200, 249)]


def test_wind_byte_ranges_reads_the_steering_level_only():
    assert wind_byte_ranges(INDEX, STEERING_FIELDS) == [(400, 449), (500, 549)]


def test_wind_byte_ranges_fails_without_both_components():
    with pytest.raises(ValueError):
        wind_byte_ranges(json.dumps({"param": "10u", "_offset": 0, "_length": 1}), SURFACE_FIELDS)


def test_encode_wind_png_maps_the_range_to_bytes():
    u = np.full((2, 3), wind.WIND_MIN, dtype=np.float32)
    v = np.full((2, 3), wind.WIND_MAX, dtype=np.float32)
    u[0, 0] = 0.0
    pixels = np.asarray(Image.open(io.BytesIO(encode_wind_png(u, v))))
    assert pixels.shape == (2, 3, 3)
    assert pixels[1, 1].tolist() == [0, 255, 0]
    assert pixels[0, 0, 0] in (127, 128)


def test_publish_writes_the_png_and_its_metadata_and_keeps_the_latest(tmp_path):
    store = WindStore(tmp_path)
    for index in range(5):
        store.publish(RUN + index * HOUR, RUN, b"png", b"steering")
    metadata = store.read_metadata()
    assert metadata["time"] == RUN + 4 * HOUR
    assert metadata["width"] == PUBLISHED_WIDTH and metadata["height"] == PUBLISHED_HEIGHT
    assert sorted(path.name for path in store.directory.glob("*.png")) == sorted(
        [f"{RUN + index * HOUR}.png" for index in (2, 3, 4)] + [f"{RUN + index * HOUR}-700hPa.png" for index in (2, 3, 4)]
    )


async def test_refresh_blends_the_steps_around_the_hour(tmp_path, monkeypatch):
    fields = {12: 0.0, 15: 30.0}

    async def fake_fetch_step(self, client, run, step):
        if run != RUN or step not in fields:
            return None
        value = np.full((GRID_HEIGHT, GRID_WIDTH), fields[step], dtype=np.float32)
        return [(value, -value), (2 * value, value)]

    monkeypatch.setattr(WindFetcher, "_fetch_step", fake_fetch_step)
    store = WindStore(tmp_path)
    fetcher = WindFetcher(store, base_url="https://example.invalid", interval_s=600)
    async with httpx.AsyncClient() as client:
        assert await fetcher.refresh(client, RUN + 13 * HOUR) is True
        assert await fetcher.refresh(client, RUN + 13 * HOUR) is False
    metadata = store.read_metadata()
    assert metadata["time"] == RUN + 13 * HOUR
    assert metadata["run"] == RUN
    pixels = np.asarray(Image.open(store.png_path(RUN + 13 * HOUR)))
    assert pixels.shape == (PUBLISHED_HEIGHT, PUBLISHED_WIDTH, 3)
    expected_u = round((10.0 - wind.WIND_MIN) / (wind.WIND_MAX - wind.WIND_MIN) * 255)
    expected_v = round((-10.0 - wind.WIND_MIN) / (wind.WIND_MAX - wind.WIND_MIN) * 255)
    assert pixels[0, 0, 0] == expected_u
    assert pixels[0, 0, 1] == expected_v
    _, steering_u, steering_v = store.read_steering()
    assert steering_u[0, 0] == pytest.approx(20.0, abs=0.4)
    assert steering_v[0, 0] == pytest.approx(10.0, abs=0.4)


@pytest.fixture
def wind_client(tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(routes.router)
    monkeypatch.setattr(routes, "wind_store", WindStore(tmp_path))
    return TestClient(app)


def test_wind_metadata_is_unavailable_before_the_first_publish(wind_client):
    assert wind_client.get("/v2/wind.json").status_code == 503


def test_wind_routes_serve_each_level_of_the_published_hour(wind_client):
    routes.wind_store.publish(RUN, RUN, b"surface", b"steering")
    metadata = wind_client.get("/v2/wind.json")
    assert metadata.status_code == 200
    body = metadata.json()
    assert body["levels"] == {"10m": f"/v2/wind/10m/{RUN}.png", "700hPa": f"/v2/wind/700hPa/{RUN}.png"}
    assert body["time"] == RUN
    png = wind_client.get(body["levels"]["700hPa"])
    assert png.status_code == 200
    assert png.content == b"steering"
    assert png.headers["content-type"] == "image/png"
    assert wind_client.get(f"/v2/wind/10m/{RUN + HOUR}.png").status_code == 404
    assert wind_client.get(f"/v2/wind/850hPa/{RUN}.png").status_code == 404


def test_wind_path_is_the_10m_level_for_older_clients(wind_client):
    routes.wind_store.publish(RUN, RUN, b"surface")
    body = wind_client.get("/v2/wind.json").json()
    assert body["levels"] == {"10m": f"/v2/wind/10m/{RUN}.png"}
    assert wind_client.get(body["path"]).content == b"surface"


def test_wind_routes_are_unavailable_when_disabled(wind_client, monkeypatch):
    monkeypatch.setattr(routes, "wind_store", None)
    assert wind_client.get("/v2/wind.json").status_code == 503
    assert wind_client.get(f"/v2/wind/10m/{RUN}.png").status_code == 503
