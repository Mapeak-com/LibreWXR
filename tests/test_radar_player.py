# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytestmark = pytest.mark.api

from librewxr.api.radar_player import router as radar_player_router


def test_radar_player_serves_the_page():
    app = FastAPI()
    app.include_router(radar_player_router)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/player")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "LibreWXR Radar Player" in response.text
    assert "v2/radar/latest" in response.text
