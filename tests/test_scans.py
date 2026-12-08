# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
import numpy as np
import pytest

from librewxr.data.scans import find_region_scans, latest_change, rain_fingerprint, region_at, region_moment
from librewxr.data.store import FrameStore, RadarFrame


def rain(seed):
    values = np.zeros((32, 32), dtype=np.uint8)
    values[seed % 32, :] = 120
    return values


def frame(timestamp, **regions):
    return RadarFrame(
        timestamp=timestamp,
        regions=regions,
        fingerprints={name: rain_fingerprint(data) for name, data in regions.items()},
    )


class TestRainFingerprint:
    def test_identical_rain_has_one_fingerprint(self):
        assert rain_fingerprint(rain(3)) == rain_fingerprint(rain(3).copy())

    def test_different_rain_differs(self):
        assert rain_fingerprint(rain(3)) != rain_fingerprint(rain(4))

    def test_no_rain_has_none(self):
        assert rain_fingerprint(np.zeros((8, 8), dtype=np.uint8)) is None


class TestFindRegionScans:
    def test_repeated_frames_are_one_scan_from_the_first_to_the_last(self):
        frames = [frame(0, A=rain(1)), frame(300, A=rain(1)), frame(600, A=rain(2)), frame(900, A=rain(2))]
        assert [(scan.time, scan.last_seen) for scan in find_region_scans(frames)["A"]] == [(0, 300), (600, 900)]

    def test_regions_keep_their_own_timing(self):
        frames = [frame(0, A=rain(1), B=rain(5)), frame(300, A=rain(2), B=rain(5)), frame(600, A=rain(3), B=rain(6))]
        scans = find_region_scans(frames)
        assert [scan.time for scan in scans["A"]] == [0, 300, 600]
        assert [scan.time for scan in scans["B"]] == [0, 600]

    def test_frames_without_rain_stay_apart(self):
        empty = np.zeros((32, 32), dtype=np.uint8)
        frames = [frame(0, A=empty), frame(300, A=empty.copy())]
        assert [scan.time for scan in find_region_scans(frames)["A"]] == [0, 300]

    def test_a_missing_frame_does_not_split_a_scan(self):
        frames = [frame(0, A=rain(1)), frame(300), frame(600, A=rain(1))]
        assert [scan.time for scan in find_region_scans(frames)["A"]] == [0]


class TestRegionMoment:
    scans = find_region_scans([frame(0, A=rain(1)), frame(600, A=rain(2)), frame(3600, A=rain(3))])["A"]

    def test_between_two_scans(self):
        moment = region_moment(self.scans, 150, 1800)
        assert (moment.before.time, moment.after.time, moment.fraction) == (0, 600, 0.25)

    def test_at_a_scan(self):
        moment = region_moment(self.scans, 600, 1800)
        assert (moment.before.time, moment.after, moment.fraction) == (600, None, 0.0)

    def test_a_wide_gap_holds_the_older_scan_for_a_while(self):
        assert region_moment(self.scans, 1200, 1800).before.time == 600
        assert region_moment(self.scans, 1200, 1800).after is None
        assert region_moment(self.scans, 3000, 1800) is None

    def test_after_the_latest_scan(self):
        assert region_moment(self.scans, 4000, 1800).before.time == 3600
        assert region_moment(self.scans, 6000, 1800) is None

    def test_before_the_first_scan(self):
        assert region_moment(self.scans, -60, 1800) is None

    def test_rain_that_does_not_change_is_held_from_its_last_repeat(self):
        scans = find_region_scans([frame(timestamp, A=rain(1)) for timestamp in range(0, 3601, 300)])["A"]
        assert region_moment(scans, 5000, 1800).before.time == 0
        assert region_moment(scans, 5500, 1800) is None


class TestLatestChange:
    def test_a_scan_that_repeats_the_last_change_is_not_played(self):
        scans = find_region_scans([frame(0, A=rain(1)), frame(600, A=rain(2)), frame(1200, A=rain(2))])["A"]
        assert latest_change(scans, 1800) == 600

    def test_rain_static_for_longer_than_the_gap_is_current(self):
        scans = find_region_scans([frame(timestamp, A=rain(1)) for timestamp in range(0, 3601, 600)])["A"]
        assert latest_change(scans, 1800) == 3600

    def test_without_rain_the_latest_scan(self):
        empty = np.zeros((32, 32), dtype=np.uint8)
        scans = find_region_scans([frame(0, A=empty), frame(600, A=empty.copy())])["A"]
        assert latest_change(scans, 1800) == 600


class TestRegionAt:
    scans = find_region_scans([frame(0, ILCOMP=rain(1), RRQPE=rain(2))])

    def test_finest_covering_region_wins(self):
        assert region_at(self.scans, 32.0, 35.0, None) == "ILCOMP"

    def test_outside_the_fine_region(self):
        assert region_at(self.scans, 36.0, 40.0, None) == "RRQPE"

    def test_no_region(self):
        assert region_at(self.scans, -70.0, 0.0, None) is None


class TestStoreScans:
    @pytest.mark.asyncio
    async def test_scans_follow_the_frames(self, tmp_path):
        store = FrameStore(max_frames=4, cache_dir=tmp_path)
        await store.add_frame(RadarFrame(timestamp=0, regions={"A": rain(1)}))
        await store.add_frame(RadarFrame(timestamp=300, regions={"A": rain(1)}))
        assert [scan.time for scan in store.region_scans()["A"]] == [0]
        await store.add_frame(RadarFrame(timestamp=300, regions={"A": rain(2)}))
        assert [scan.time for scan in store.region_scans()["A"]] == [0, 300]

    @pytest.mark.asyncio
    async def test_fingerprints_survive_the_state_snapshot(self, tmp_path):
        store = FrameStore(max_frames=4, cache_dir=tmp_path)
        await store.add_frame(RadarFrame(timestamp=0, regions={"A": rain(1)}))
        await store.add_frame(RadarFrame(timestamp=300, regions={"A": rain(1)}))
        reader = FrameStore.__new__(FrameStore)
        reader.__setstate__(store.__getstate__())
        assert [scan.time for scan in reader.region_scans()["A"]] == [0]
