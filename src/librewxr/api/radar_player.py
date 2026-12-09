# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey

"""A page that plays the radar of the area in view the way a client would.

Every region scans and publishes at its own pace, so whether the animation
moves smoothly and how fresh its last moment is depends on where one looks.
``radar_player.html`` plays the moments of ``weather-maps.json`` up to the
latest scan of the region under the map centre (``/v2/radar/latest``),
pauses on it and plays the forecast past it, and shows that region and the
age of its data, with particles moving along the wind of ``/v2/wind.json``
over it.  It loads MapLibre and the base map from public CDNs, like the
dashboard's map does.

The router is only included when ``settings.radar_player_enabled`` is true.
"""

from importlib.resources import files

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from librewxr.config import settings

router = APIRouter()

_RADAR_PLAYER_HTML = files("librewxr.api").joinpath("radar_player.html").read_text(encoding="utf-8")


@router.get(settings.radar_player_path, response_class=HTMLResponse)
async def radar_player() -> HTMLResponse:
    """Serve the packaged radar player page."""
    return HTMLResponse(_RADAR_PLAYER_HTML)
