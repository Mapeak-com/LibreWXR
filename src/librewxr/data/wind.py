# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""10 m wind of the current hour, for wind-particle overlays.

The pipeline fetches the two ECMWF IFS open-data forecast steps around the
current hour (3-hourly, 0.25 degrees, global), blends them linearly to the
hour and publishes the result as one PNG under ``<cache_dir>/wind/`` with a
``wind.json`` describing it.  Like lightning, the files are the
cross-process handoff - there is no ``state.json`` section - and render
workers serve them as they are.

Only the ``10u`` and ``10v`` fields are downloaded: the ``.index`` file
next to every GRIB2 file gives their byte ranges, about 0.7 MB each.
ECMWF open data is CC BY 4.0.
"""

import asyncio
import io
import json
import logging
import os
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from librewxr.config import settings
from librewxr.data.retry import retry_get

logger = logging.getLogger(__name__)

WIND_DIR_NAME = "wind"
METADATA_FILE_NAME = "wind.json"

# The open-data 0.25 degree grid: rows from 90N to 90S, columns from 180W
# to 179.75E.
GRID_WIDTH = 1440
GRID_HEIGHT = 721

# Every second point of the open-data grid is published: 0.5 degrees is
# finer than particles need, at a quarter of the PNG size.
PUBLISHED_STRIDE = 2
PUBLISHED_WIDTH = GRID_WIDTH // PUBLISHED_STRIDE
PUBLISHED_HEIGHT = GRID_HEIGHT // PUBLISHED_STRIDE + 1
PUBLISHED_RESOLUTION = 0.25 * PUBLISHED_STRIDE

# The wind speed range one channel byte spans, in m/s, the same for u and v.
WIND_MIN = -50.0
WIND_MAX = 50.0

STEP_HOURS = 3
RUN_HOURS = 6
# Runs older than this are not tried: a newer one is always published by then.
RUNS_TO_TRY = 4
HOUR = 3600

# The PNGs kept next to the current one, so a client that read wind.json
# just before a new hour was published still finds the file it names.
PNGS_TO_KEEP = 3


def current_hour(now: float) -> int:
    """The whole hour nearest to ``now``, the time the published wind is for."""
    return int(round(now / HOUR)) * HOUR


def forecast_steps(hour: int, run: int) -> tuple[int, int, float]:
    """The forecast steps (hours) of ``run`` around ``hour`` and how far ``hour`` is from the first."""
    lead_hours = (hour - run) / HOUR
    before = int(lead_hours // STEP_HOURS) * STEP_HOURS
    return before, before + STEP_HOURS, (lead_hours - before) / STEP_HOURS


def recent_runs(hour: int) -> list[int]:
    """The forecast runs to try for ``hour``, newest first."""
    latest = hour // (RUN_HOURS * HOUR) * (RUN_HOURS * HOUR)
    return [latest - index * RUN_HOURS * HOUR for index in range(RUNS_TO_TRY)]


def grib_url(base_url: str, run: int, step: int) -> str:
    """The open-data GRIB2 file of one forecast step, as ECMWF names it."""
    run_time = time.gmtime(run)
    day = time.strftime("%Y%m%d", run_time)
    run_hour = time.strftime("%H", run_time)
    return f"{base_url.rstrip('/')}/{day}/{run_hour}z/ifs/0p25/oper/{day}{run_hour}0000-{step}h-oper-fc.grib2"


def wind_byte_ranges(index_text: str) -> list[tuple[int, int]]:
    """The byte ranges of the ``10u`` and ``10v`` messages, read from a GRIB2 ``.index`` file."""
    ranges = {}
    for line in index_text.splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("param") in ("10u", "10v"):
            ranges[entry["param"]] = (entry["_offset"], entry["_offset"] + entry["_length"] - 1)
    if len(ranges) != 2:
        raise ValueError("the index does not list both 10u and 10v")
    return [ranges["10u"], ranges["10v"]]


def decode_wind(grib_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    """The u and v components of the two GRIB2 messages, as (721, 1440) float32 arrays."""
    import xarray as xr

    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tmp:
        tmp.write(grib_bytes)
        tmp_path = tmp.name
    try:
        dataset = xr.open_dataset(tmp_path, engine="cfgrib", backend_kwargs={"indexpath": ""}).compute()
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    u = dataset["u10"].values.astype(np.float32)
    v = dataset["v10"].values.astype(np.float32)
    if u.shape != (GRID_HEIGHT, GRID_WIDTH) or v.shape != (GRID_HEIGHT, GRID_WIDTH):
        raise ValueError(f"unexpected wind grid shape {u.shape}")
    return u, v


def encode_wind_png(u: np.ndarray, v: np.ndarray) -> bytes:
    """u in the red channel and v in the green one, ``WIND_MIN``..``WIND_MAX`` mapped to 0..255."""
    def to_bytes(component: np.ndarray) -> np.ndarray:
        scaled = (np.nan_to_num(component) - WIND_MIN) / (WIND_MAX - WIND_MIN) * 255.0
        return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)

    rgb = np.zeros((u.shape[0], u.shape[1], 3), dtype=np.uint8)
    rgb[..., 0] = to_bytes(u)
    rgb[..., 1] = to_bytes(v)
    buffer = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


class WindStore:
    """The published wind files under ``<cache_dir>/wind/``, written by the pipeline and read by the renderers."""

    def __init__(self, cache_dir: Path):
        self.directory = Path(cache_dir) / WIND_DIR_NAME

    def png_path(self, hour: int) -> Path:
        return self.directory / f"{hour}.png"

    def read_metadata(self) -> dict | None:
        try:
            return json.loads((self.directory / METADATA_FILE_NAME).read_text())
        except (OSError, ValueError):
            return None

    def publish(self, hour: int, run: int, png: bytes) -> None:
        """Writes the PNG before the metadata that names it, each atomically, and drops the old PNGs."""
        self.directory.mkdir(parents=True, exist_ok=True)
        self._write_atomically(self.png_path(hour), png)
        metadata = {
            "time": hour,
            "run": run,
            "width": PUBLISHED_WIDTH,
            "height": PUBLISHED_HEIGHT,
            "west": -180.0,
            "north": 90.0,
            "resolution": PUBLISHED_RESOLUTION,
            "min": WIND_MIN,
            "max": WIND_MAX,
        }
        self._write_atomically(self.directory / METADATA_FILE_NAME, json.dumps(metadata).encode())
        pngs = sorted(self.directory.glob("*.png"), key=lambda path: int(path.stem) if path.stem.isdigit() else 0)
        for old in pngs[:-PNGS_TO_KEEP]:
            old.unlink(missing_ok=True)

    @staticmethod
    def _write_atomically(path: Path, data: bytes) -> None:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)


class WindFetcher:
    """Publishes the wind of the current hour once per hour, checking every ``interval_s``."""

    def __init__(self, store: WindStore, *, base_url: str, interval_s: int):
        self._store = store
        self._base_url = base_url
        self._interval_s = interval_s
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        self._task = asyncio.create_task(self._fetch_loop())

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _fetch_loop(self) -> None:
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            while True:
                try:
                    await self.refresh(client, time.time())
                except Exception:
                    logger.exception("Wind: fetch failed")
                await asyncio.sleep(self._interval_s)

    async def refresh(self, client: httpx.AsyncClient, now: float) -> bool:
        """Publishes the wind of the hour nearest ``now`` unless it already is; True when it published."""
        hour = current_hour(now)
        metadata = self._store.read_metadata()
        if metadata is not None and metadata.get("time") == hour:
            return False
        for run in recent_runs(hour):
            before, after, fraction = forecast_steps(hour, run)
            fields = []
            for step in (before, after):
                field = await self._fetch_step(client, run, step)
                if field is None:
                    break
                fields.append(field)
            if len(fields) < 2:
                continue
            (u_before, v_before), (u_after, v_after) = fields
            u = (u_before + (u_after - u_before) * fraction)[::PUBLISHED_STRIDE, ::PUBLISHED_STRIDE]
            v = (v_before + (v_after - v_before) * fraction)[::PUBLISHED_STRIDE, ::PUBLISHED_STRIDE]
            png = await asyncio.to_thread(encode_wind_png, u, v)
            self._store.publish(hour, run, png)
            logger.info("Wind: published %d from run %d (steps %d-%d)", hour, run, before, after)
            return True
        logger.warning("Wind: no published run covers %d yet", hour)
        return False

    async def _fetch_step(self, client: httpx.AsyncClient, run: int, step: int) -> tuple[np.ndarray, np.ndarray] | None:
        """The wind of one forecast step, or None when the step is not published (yet)."""
        url = grib_url(self._base_url, run, step)
        index = await retry_get(client, url.removesuffix(".grib2") + ".index", log_name="Wind index")
        if index is None or index.status_code != 200:
            return None
        messages = []
        for start, end in wind_byte_ranges(index.text):
            response = await retry_get(client, url, headers={"Range": f"bytes={start}-{end}"}, log_name="Wind data")
            if response is None:
                return None
            response.raise_for_status()
            messages.append(response.content)
        return await asyncio.to_thread(decode_wind, b"".join(messages))
