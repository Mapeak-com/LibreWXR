# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Each region's rain up to a few minutes past now, moved on from its latest scan.

Regions publish at their own pace and late - IMS's newest scan is often 10 to
20 minutes old - so a forecast that reaches ``forecast_sec`` past now starts
from each region's own latest scan.  The rain's motion is measured with
optical flow between the region's last few scans; where there is too little
rain to measure it, the 700 hPa wind of ``data/wind.py`` takes over.  The
latest scan is moved along that motion to every step and softened the more
the further ahead it is, as its position grows less certain.

The steps are forecast scans of the region, ``STEP_SEC`` apart.
The pipeline writes them under ``<cache_dir>/forecast/`` with a
``forecast.json`` naming them - the handoff to the render workers, like
lightning and wind - and the render workers add them after the region's real
scans, so a tile is drawn from them, and between them, the way it is drawn
from real scans.
"""

import json
import logging
import math
import os
import shutil
import threading
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

from librewxr.config import settings
from librewxr.data.regions import REGIONS, RegionDef
from librewxr.data.scans import RegionScan, rain_fingerprint
from librewxr.data.wind import WindStore
from librewxr.tiles.coordinates import _laea_forward, _tmerc_forward

logger = logging.getLogger(__name__)

FORECAST_DIR_NAME = "forecast"
INDEX_FILE_NAME = "forecast.json"

# The scans the motion is measured from: more than two so one noisy scan
# does not swing it.
MOTION_SCANS = 3

# Optical flow runs on the region downscaled to at most this many pixels a
# side - the motion is smooth, and the largest regions are thousands wide.
FLOW_MAX_SIZE = 512

# The scans are blurred this much (downscaled pixels) before their motion is
# measured, which gives a flat area of rain some texture to follow, and the
# motion is averaged over this much, a rain system moving as one.
PRE_BLUR_SIGMA = 2.0
MOTION_SMOOTH_SIGMA = 12.0

# A region whose latest scan is older than this is not forecast - its source
# has stopped, and moving hour-old rain says nothing about now.
STALE_SCAN_SEC = 3600

# How much a pixel's motion comes from the radar rather than the wind: the
# share of rain around it (blurred over this many downscaled pixels) times
# the gain, so a few showers are enough to trust what they show.
CONFIDENCE_SIGMA = 6.0
CONFIDENCE_GAIN = 4.0

# The wind is sampled on a lat/lon grid of this many points a side over the
# region and spread over this many cells a side of its grid.
WIND_SAMPLES = 60
WIND_CELLS = 32
EARTH_RADIUS_M = 6371000.0

# Rows moved at a time, which bounds the memory of the largest regions.
STRIP_ROWS = 256

# How much a step is blurred for each hour ahead, in km.  Enough to show the
# position growing less certain; much more and the cores of showers fade
# within half an hour.
SOFTEN_KM_PER_HOUR = 1.5

# The time between two forecast steps.  The minutes between them are drawn
# by moving the rain from one to the next, like the minutes between scans,
# so a step every 10 min plays as smoothly as one every 5 at half the files -
# a step of the largest regions is tens of megabytes.
STEP_SEC = 600


def forecast_times(latest: int, now: float, step: int, horizon: int) -> list[int]:
    """The steps after ``latest``, ``step`` apart, up to the first at or past ``now + horizon``."""
    count = math.ceil((now + horizon - latest) / step)
    return [latest + index * step for index in range(1, count + 1)]


def region_pixels(region: RegionDef, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The (column, row) of points on the region's grid, in whichever projection it is."""
    if region.proj == "laea":
        x, y = _laea_forward(lon, lat, region)
    elif region.proj == "tmerc":
        x, y = _tmerc_forward(lon, lat, region)
    else:
        return (lon - region.west) / region.pixel_size, (region.north - lat) / region._ps_y
    return (x - region.grid_x_min) / region.grid_scale, (region.grid_y_max - y) / region.grid_scale


def kilometers_per_pixel(region: RegionDef) -> float:
    if region.proj in ("laea", "tmerc"):
        return region.grid_scale / 1000.0
    return region._ps_y * 111.32


def _downscale(data: np.ndarray, factor: int) -> np.ndarray:
    height, width = data.shape
    size = (max(1, width // factor), max(1, height // factor))
    return cv2.resize(np.asarray(data, dtype=np.uint8), size, interpolation=cv2.INTER_AREA)


def radar_motion(scans: list[RegionScan], factor: int) -> tuple[np.ndarray, np.ndarray] | None:
    """The rain's motion, in downscaled pixels per second, averaged over consecutive pairs of ``scans``.

    Optical flow sees motion only where the rain has edges, so each pair's
    flow is averaged around every pixel weighted by the edges it was
    measured on: the motion of a shower's edges carries its flat middle
    along, and a pixel far from any edge keeps no motion of its own.
    """
    if len(scans) < 2:
        return None
    images = [cv2.GaussianBlur(_downscale(scan.data, factor), (0, 0), sigmaX=PRE_BLUR_SIGMA) for scan in scans]
    weighted = 0.0
    weights = 0.0
    for before, after, scan_before, scan_after in zip(images, images[1:], scans, scans[1:]):
        flow = cv2.calcOpticalFlowFarneback(
            before, after, None, pyr_scale=0.5, levels=4, winsize=25,
            iterations=3, poly_n=7, poly_sigma=1.5, flags=0,
        ) / float(scan_after.time - scan_before.time)
        edges = np.hypot(cv2.Sobel(before, cv2.CV_32F, 1, 0), cv2.Sobel(before, cv2.CV_32F, 0, 1))
        weighted = weighted + flow * edges[..., np.newaxis]
        weights = weights + edges
    sigma = MOTION_SMOOTH_SIGMA
    smoothed = cv2.GaussianBlur(np.asarray(weighted, dtype=np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    smoothed_weights = cv2.GaussianBlur(np.asarray(weights, dtype=np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    motion = smoothed / np.maximum(smoothed_weights, 1e-3)[..., np.newaxis]
    return motion[..., 0], motion[..., 1]


def rain_confidence(data: np.ndarray, factor: int) -> np.ndarray:
    """How much to trust the radar's motion at each downscaled pixel, from 0 where there is no rain near to 1."""
    threshold = max(1, int((settings.noise_floor_dbz + 32) * 2))
    rain = (_downscale(data, factor) >= threshold).astype(np.float32)
    blurred = cv2.GaussianBlur(rain, (0, 0), sigmaX=CONFIDENCE_SIGMA, sigmaY=CONFIDENCE_SIGMA)
    return np.clip(blurred * CONFIDENCE_GAIN, 0.0, 1.0)


def wind_motion(
    region: RegionDef, steering: tuple[dict, np.ndarray, np.ndarray], shape: tuple[int, int], factor: int,
) -> tuple[np.ndarray, np.ndarray]:
    """The 700 hPa wind as motion on the region's downscaled grid, in pixels per second.

    The wind is sampled on a lat/lon grid over the region, and each sample is
    projected where it is and where the wind carries it, which handles every
    projection the same way.  Each cell of a coarse grid then takes the
    sample nearest to it, and the cells are stretched over the grid.
    """
    metadata, u_grid, v_grid = steering
    lats, lons = np.meshgrid(
        np.linspace(region.south, region.north, WIND_SAMPLES),
        np.linspace(region.west, region.east, WIND_SAMPLES),
        indexing="ij",
    )
    rows = np.clip((metadata["north"] - lats) / metadata["resolution"], 0, u_grid.shape[0] - 1)
    columns = ((lons - metadata["west"]) / metadata["resolution"]) % u_grid.shape[1]
    u = cv2.remap(u_grid, columns.astype(np.float32), rows.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    v = cv2.remap(v_grid, columns.astype(np.float32), rows.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    probe = 600.0
    meters_per_degree = EARTH_RADIUS_M * math.pi / 180.0
    moved_lats = lats + v * probe / meters_per_degree
    moved_lons = lons + u * probe / (meters_per_degree * np.maximum(np.cos(np.radians(lats)), 0.01))
    columns_from, rows_from = region_pixels(region, lons, lats)
    columns_to, rows_to = region_pixels(region, moved_lons, moved_lats)
    velocity_x = ((columns_to - columns_from) / probe / factor).ravel()
    velocity_y = ((rows_to - rows_from) / probe / factor).ravel()
    sample_x = (columns_from / factor).ravel()
    sample_y = (rows_from / factor).ravel()

    height, width = shape
    cell_x, cell_y = np.meshgrid(
        (np.arange(WIND_CELLS) + 0.5) * width / WIND_CELLS,
        (np.arange(WIND_CELLS) + 0.5) * height / WIND_CELLS,
    )
    distances = (cell_x.reshape(-1, 1) - sample_x) ** 2 + (cell_y.reshape(-1, 1) - sample_y) ** 2
    nearest = distances.argmin(axis=1)
    cells_x = velocity_x[nearest].reshape(WIND_CELLS, WIND_CELLS).astype(np.float32)
    cells_y = velocity_y[nearest].reshape(WIND_CELLS, WIND_CELLS).astype(np.float32)
    return (
        cv2.resize(cells_x, (width, height), interpolation=cv2.INTER_LINEAR),
        cv2.resize(cells_y, (width, height), interpolation=cv2.INTER_LINEAR),
    )


def move_rain(data: np.ndarray, motion_x: np.ndarray, motion_y: np.ndarray, factor: int, lead: float) -> np.ndarray:
    """The scan moved ``lead`` seconds along the motion, read back from where each pixel's rain comes from.

    Reads the nearest pixel rather than blending four: blending a shower's
    edge with the dry pixels around it drops it below the noise floor, and a
    moved scan would lose its smaller showers.  Runs a strip of rows at a
    time, sampling the downscaled motion at each pixel, so the largest
    regions never hold full-size coordinate grids.
    """
    height, width = data.shape
    source = np.asarray(data, dtype=np.uint8)
    moved = np.empty((height, width), dtype=np.uint8)
    xs = np.arange(width, dtype=np.float32)
    for top in range(0, height, STRIP_ROWS):
        rows = np.arange(top, min(top + STRIP_ROWS, height), dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs, rows)
        small_x = (grid_x + 0.5) / factor - 0.5
        small_y = (grid_y + 0.5) / factor - 0.5
        velocity_x = cv2.remap(motion_x, small_x, small_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        velocity_y = cv2.remap(motion_y, small_x, small_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        moved[top:top + len(rows)] = cv2.remap(
            source, grid_x - velocity_x * factor * lead, grid_y - velocity_y * factor * lead,
            cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
    return moved


def soften(data: np.ndarray, region: RegionDef, lead: float) -> np.ndarray:
    """Blurs a step over ``SOFTEN_KM_PER_HOUR`` for every hour ahead, so a far step looks as uncertain as it is.

    A pixel that holds rain keeps at least the noise floor, so the blur
    smooths the rain without shrinking it - blurred on their own, small and
    light showers would fade below the floor and vanish.
    """
    sigma = SOFTEN_KM_PER_HOUR * lead / 3600.0 / kilometers_per_pixel(region)
    if sigma < 0.3:
        return data
    threshold = max(1, int((settings.noise_floor_dbz + 32) * 2))
    blurred = cv2.GaussianBlur(np.asarray(data, dtype=np.uint8), (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.where(np.asarray(data) >= threshold, np.maximum(blurred, threshold), blurred).astype(np.uint8)


class ForecastStore:
    """The forecast scans under ``<cache_dir>/forecast/``, written by the pipeline and read by the render workers.

    A step is stored deflated: it is mostly dry pixels, so it is a few
    percent of its size, and the largest regions' steps would otherwise
    write hundreds of megabytes every cycle.  A render worker inflates a
    region's steps only when a tile first needs them.
    """

    def __init__(self, cache_dir: Path):
        self.directory = Path(cache_dir) / FORECAST_DIR_NAME
        self._lock = threading.Lock()
        self._loaded_mtime: float | None = None
        self._index: dict = {}
        self._steps: dict[str, list[RegionScan]] = {}

    @property
    def index_path(self) -> Path:
        return self.directory / INDEX_FILE_NAME

    def read_index(self) -> dict | None:
        try:
            return json.loads(self.index_path.read_text())
        except (OSError, ValueError):
            return None

    def version(self) -> tuple[float | None, int]:
        """A version that changes with every published forecast, and the moment the forecast reaches.

        Rereads ``forecast.json`` only when it was rewritten, checked with a stat.
        """
        try:
            mtime = self.index_path.stat().st_mtime
        except OSError:
            return None, 0
        with self._lock:
            if mtime != self._loaded_mtime:
                self._index = self.read_index() or {}
                self._steps = {}
                self._loaded_mtime = mtime
            return self._loaded_mtime, self._index.get("end", 0)

    def region_steps(self, name: str) -> list[RegionScan]:
        """The forecast scans of one region, inflated on first use of each published forecast."""
        self.version()
        with self._lock:
            if name in self._steps:
                return self._steps[name]
            region = self._index.get("regions", {}).get(name)
            steps: list[RegionScan] = []
            if region is not None:
                try:
                    steps = [
                        RegionScan(
                            time=step["time"], last_seen=step["time"],
                            data=self.load_step(step["file"], tuple(region["shape"])),
                            fingerprint=step["fingerprint"],
                        )
                        for step in region["steps"]
                    ]
                except (OSError, zlib.error, ValueError):
                    logger.warning("Forecast: steps of %s are missing", name)
                    steps = []
            self._steps[name] = steps
            return steps

    def load_step(self, relative: str, shape: tuple[int, int]) -> np.ndarray:
        return np.frombuffer(zlib.decompress((self.directory / relative).read_bytes()), dtype=np.uint8).reshape(shape)

    def save_step(self, relative: str, data: np.ndarray) -> None:
        path = self.directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(zlib.compress(np.ascontiguousarray(data, dtype=np.uint8).tobytes(), 1))
        os.replace(tmp, path)

    def publish(self, index: dict) -> None:
        """Writes ``forecast.json`` atomically and drops every anchor but the current and previous of each region."""
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_name(f".{INDEX_FILE_NAME}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(index))
        os.replace(tmp, self.index_path)
        for region_dir in self.directory.iterdir():
            if not region_dir.is_dir():
                continue
            current = index["regions"].get(region_dir.name, {}).get("anchor")
            anchors = sorted((path for path in region_dir.iterdir() if path.name.isdigit()), key=lambda path: int(path.name))
            keep = [path for path in anchors if current is not None and int(path.name) <= current][-2:]
            for anchor_dir in anchors:
                if anchor_dir not in keep:
                    shutil.rmtree(anchor_dir, ignore_errors=True)


class ForecastGenerator:
    """Forecasts every region after each fetch cycle, reusing the motion and the steps of an unchanged latest scan."""

    def __init__(self, frame_store, forecast_store: ForecastStore, wind_store: WindStore | None):
        self._frame_store = frame_store
        self._forecast_store = forecast_store
        self._wind_store = wind_store
        self._motions: dict[str, tuple[int, int, np.ndarray, np.ndarray]] = {}
        self._fingerprints: dict[str, str | None] = {}

    def generate(self, now: float | None = None) -> dict:
        """Forecasts every region whose latest scan is recent, publishes the index and returns it."""
        started = time.monotonic()
        now = time.time() if now is None else now
        steering = self._wind_store.read_steering() if self._wind_store is not None else None
        regions: dict[str, dict] = {}
        for name, scans in self._frame_store.region_scans().items():
            region = REGIONS.get(name)
            if region is None or not scans or now - scans[-1].time > STALE_SCAN_SEC:
                continue
            try:
                regions[name] = self._forecast_region(region, scans, now, STEP_SEC, steering)
            except Exception:
                logger.exception("Forecast of %s failed", name)
        end = max((region["steps"][-1]["time"] for region in regions.values() if region["steps"]), default=0)
        index = {"generated": int(now), "end": end, "regions": regions}
        self._forecast_store.publish(index)
        self._motions = {name: motion for name, motion in self._motions.items() if name in regions}
        listed = {step["file"] for region in regions.values() for step in region["steps"]}
        self._fingerprints = {path: value for path, value in self._fingerprints.items() if path in listed}
        logger.info("Forecast: %d regions to %d in %.1fs", len(regions), end, time.monotonic() - started)
        return index

    def _forecast_region(
        self, region: RegionDef, scans: list[RegionScan], now: float, step: int,
        steering: tuple[dict, np.ndarray, np.ndarray] | None,
    ) -> dict:
        latest = scans[-1]
        motion_x, motion_y, factor = self._motion(region, scans, steering)
        steps = []
        for step_time in forecast_times(latest.time, now, step, settings.forecast_sec):
            relative = f"{region.name}/{latest.time}/{step_time}.u8.z"
            if relative not in self._fingerprints or not (self._forecast_store.directory / relative).exists():
                lead = float(step_time - latest.time)
                data = soften(move_rain(latest.data, motion_x, motion_y, factor, lead), region, lead)
                self._forecast_store.save_step(relative, data)
                self._fingerprints[relative] = rain_fingerprint(data)
            steps.append({"time": step_time, "file": relative, "fingerprint": self._fingerprints[relative]})
        return {"anchor": latest.time, "shape": list(latest.data.shape), "steps": steps}

    def _motion(
        self, region: RegionDef, scans: list[RegionScan], steering: tuple[dict, np.ndarray, np.ndarray] | None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """The motion of the region's latest scan, measured once per scan: radar where it rains, wind elsewhere."""
        latest = scans[-1]
        cached = self._motions.get(region.name)
        if cached is not None and cached[0] == latest.time:
            return cached[2], cached[3], cached[1]
        height, width = latest.data.shape
        factor = max(1, math.ceil(max(height, width) / FLOW_MAX_SIZE))
        recent = [scan for scan in scans[-MOTION_SCANS:] if latest.time - scan.time <= settings.scan_max_gap_sec]
        radar = radar_motion(recent, factor)
        shape = _downscale(latest.data, factor).shape
        wind = wind_motion(region, steering, shape, factor) if steering is not None else None
        if radar is None and wind is None:
            motion_x = np.zeros(shape, dtype=np.float32)
            motion_y = np.zeros(shape, dtype=np.float32)
        elif wind is None:
            motion_x, motion_y = radar
        elif radar is None:
            motion_x, motion_y = wind
        else:
            confidence = rain_confidence(latest.data, factor)
            motion_x = confidence * radar[0] + (1.0 - confidence) * wind[0]
            motion_y = confidence * radar[1] + (1.0 - confidence) * wind[1]
        motion_x = np.ascontiguousarray(motion_x, dtype=np.float32)
        motion_y = np.ascontiguousarray(motion_y, dtype=np.float32)
        self._motions[region.name] = (latest.time, factor, motion_x, motion_y)
        return motion_x, motion_y, factor
