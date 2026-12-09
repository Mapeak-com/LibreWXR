# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
import asyncio
import time

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from librewxr.api import routes
from librewxr.config import settings
from librewxr.data.store import FrameStore, RadarFrame
from librewxr.data.forecast import ForecastGenerator, ForecastStore
from librewxr.tiles.cache import TileCache
from librewxr.tiles.coordinates import COMPOSITE_HEIGHT, COMPOSITE_WIDTH

TILE = "256/4/3/6/2/0_0.png"


def blob(column):
    data = np.zeros((COMPOSITE_HEIGHT, COMPOSITE_WIDTH), dtype=np.uint8)
    data[2500:2700, column:column + 200] = 128
    return data


@pytest.fixture
def scans_client(monkeypatch):
    """A region that scans every 10 min, stored in 5-min frames: the middle frame repeats the first scan."""
    start = int(time.time() // 600) * 600 - 1200
    store = FrameStore(max_frames=12)
    asyncio.run(store.add_frame(RadarFrame(timestamp=start, regions={"USCOMP": blob(6000)})))
    asyncio.run(store.add_frame(RadarFrame(timestamp=start + 300, regions={"USCOMP": blob(6000)})))
    asyncio.run(store.add_frame(RadarFrame(timestamp=start + 600, regions={"USCOMP": blob(6100)})))
    monkeypatch.setattr(routes, "frame_store", store)
    monkeypatch.setattr(routes, "tile_cache", TileCache(max_mb=10))
    monkeypatch.setattr(routes, "nowcast_store", None)
    monkeypatch.setattr(routes, "enabled_regions", ["USCOMP"])
    monkeypatch.setattr(routes, "satellite_grids", {})
    monkeypatch.setattr(routes, "_latest_ts_cache", None)
    monkeypatch.setattr(settings, "interpolation_step_sec", 60)
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, start


@pytest.fixture
def forecast_client(scans_client, tmp_path, monkeypatch):
    """The region of ``scans_client`` forecast 10 min past its latest scan."""
    client, start = scans_client
    monkeypatch.setattr(settings, "forecast_sec", 600)
    store = ForecastStore(tmp_path)
    ForecastGenerator(routes.frame_store, store, None).generate(now=start + 600)
    monkeypatch.setattr(routes, "forecast_store", store)
    monkeypatch.setattr(routes, "_scans_with_forecast_cache", None)
    return client, start


class TestScanListing:
    def test_lists_every_step_between_the_frames(self, scans_client):
        client, start = scans_client
        past = client.get("/public/weather-maps.json").json()["radar"]["past"]
        assert [entry["time"] for entry in past] == list(range(start, start + 601, 60))


class TestScanTiles:
    def test_a_repeated_frame_is_drawn_between_the_scans(self, scans_client):
        client, start = scans_client
        first = client.get(f"/v2/radar/{start}/{TILE}")
        repeated = client.get(f"/v2/radar/{start + 300}/{TILE}")
        assert repeated.status_code == 200
        assert repeated.content != first.content
        assert "max-age=7200" in repeated.headers["cache-control"]

    def test_every_minute_differs(self, scans_client):
        client, start = scans_client
        tiles = [client.get(f"/v2/radar/{start + offset}/{TILE}").content for offset in range(0, 601, 60)]
        assert all(a != b for a, b in zip(tiles, tiles[1:]))


class TestRadarLatest:
    def test_latest_scan_of_the_region_at_the_point(self, scans_client):
        client, start = scans_client
        response = client.get("/v2/radar/latest", params={"lat": 39.0, "lon": -95.0})
        assert response.status_code == 200
        assert response.json() == {"region": "USCOMP", "time": start + 600}

    def test_a_scan_new_only_elsewhere_ends_the_area_at_its_last_change(self, scans_client, monkeypatch):
        client, start = scans_client
        elsewhere = blob(6100)
        elsewhere[500:600, 1000:1100] = 128
        asyncio.run(routes.frame_store.add_frame(RadarFrame(timestamp=start + 1200, regions={"USCOMP": elsewhere})))
        response = client.get("/v2/radar/latest", params={"lat": 37.0, "lon": -95.5})
        assert response.json() == {"region": "USCOMP", "time": start + 600}

    def test_point_without_radar(self, scans_client):
        client, _ = scans_client
        assert client.get("/v2/radar/latest", params={"lat": -60.0, "lon": 0.0}).status_code == 404


class TestForecast:
    def test_lists_every_minute_of_the_forecast(self, forecast_client):
        client, start = forecast_client
        nowcast = client.get("/public/weather-maps.json").json()["radar"]["nowcast"]
        assert [entry["time"] for entry in nowcast] == list(range(start + 660, start + 1201, 60))

    def test_draws_the_rain_past_the_latest_scan(self, forecast_client):
        client, start = forecast_client
        latest = client.get(f"/v2/radar/{start + 600}/{TILE}")
        forecast = client.get(f"/v2/radar/{start + 900}/{TILE}")
        assert forecast.status_code == 200
        assert forecast.content != latest.content
        assert "max-age=60" in forecast.headers["cache-control"]

    def test_every_forecast_minute_differs(self, forecast_client):
        client, start = forecast_client
        tiles = [client.get(f"/v2/radar/{start + offset}/{TILE}").content for offset in range(600, 1201, 60)]
        assert all(a != b for a, b in zip(tiles, tiles[1:]))

    def test_draws_a_forecast_step_that_falls_on_a_stored_frame(self, forecast_client):
        client, start = forecast_client
        forecast = client.get(f"/v2/radar/{start + 1200}/{TILE}")
        asyncio.run(routes.frame_store.add_frame(RadarFrame(timestamp=start + 1200, regions={})))
        routes._latest_ts_cache = None
        step = client.get(f"/v2/radar/{start + 1200}/{TILE}")
        assert step.status_code == 200
        assert step.content == forecast.content
        assert "max-age=60" in step.headers["cache-control"]

    def test_lists_no_further_than_the_forecast_past_now(self, forecast_client, tmp_path):
        client, start = forecast_client
        store = ForecastStore(tmp_path / "far")
        index = ForecastGenerator(routes.frame_store, store, None).generate(now=start + 3000)
        routes.forecast_store = store
        routes._scans_with_forecast_cache = None
        nowcast = client.get("/public/weather-maps.json").json()["radar"]["nowcast"]
        assert nowcast[-1]["time"] <= time.time() + settings.forecast_sec
        assert nowcast[-1]["time"] < index["end"]

    def test_nothing_past_the_forecast(self, forecast_client):
        client, start = forecast_client
        assert client.get(f"/v2/radar/{start + 1500}/{TILE}").status_code == 404
