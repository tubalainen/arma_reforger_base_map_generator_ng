"""
The road bed is laid again round the buildings it would harm, and what a lay
works out without reading the buildings is handed to the next one
(``road_bed.BedRelay``). The result must be the one of laying every bed from
nothing, to the last bit: the heightmap, every number and raster of the
stats, the entrances, and the bridge plans as the last lay left them.

The reference here is the loop as it was: ``build_road_bed`` with no relay,
every time. The scene (``road_bed_scene``) is shown to hold what each carried
part is for before anything is compared.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import services.heightmap_generator as hg
import services.road_bed as road_bed
from config.roads import ROAD_DITCH_PROP
from tests.road_bed_scene import CELL, build_scene, run_bed_step


def _lay_from_nothing(
    elevation, roads, transformer, cell_size_m, water_mask_union, buildings, no_ditch,
    open_mask=None, bridges=None, field_ditches=None, fords=None,
):
    """``heightmap_generator._lay_road_bed`` as it was before the relay."""
    from services.building_pads import building_ground_masks, buildings_needing_their_ground
    from services.road_bed import build_road_bed

    bedded, stats = build_road_bed(
        elevation, roads, transformer, cell_size_m,
        protect_mask=water_mask_union, no_ditch_mask=no_ditch,
        open_mask=open_mask, bridges=bridges, field_ditches=field_ditches, fords=fords,
    )
    kept_buildings = 0
    if stats is not None and buildings:
        theirs: list = []
        seen: set[int] = set()
        for _ in range(hg._ROAD_BED_BUILDING_ROUNDS):
            more = [
                building for building in buildings_needing_their_ground(
                    elevation, bedded, buildings, transformer, cell_size_m,
                )
                if id(building) not in seen
            ]
            if not more:
                break
            theirs.extend(more)
            seen.update(id(building) for building in more)
            masks = building_ground_masks(theirs, transformer, elevation.shape, cell_size_m)
            if masks is None:
                break
            del bedded
            bedded, stats = build_road_bed(
                elevation, roads, transformer, cell_size_m,
                protect_mask=water_mask_union, building_masks=masks,
                no_ditch_mask=no_ditch, open_mask=open_mask, bridges=bridges,
                field_ditches=field_ditches, fords=fords,
            )
            kept_buildings = len(theirs)
            if stats is None:
                break
    if stats is not None:
        stats["buildings_kept_their_ground"] = kept_buildings
    return bedded, stats


def _differences(a, b, path="") -> list[str]:
    """Where two results differ: arrays by dtype, shape and every bit."""
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        a = {**{f.name: getattr(a, f.name) for f in dataclasses.fields(a)}, **vars(a)}
        b = {**{f.name: getattr(b, f.name) for f in dataclasses.fields(b)}, **vars(b)}
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
            return [f"{path}: {type(a).__name__} / {type(b).__name__}"]
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            return [f"{path}: arrays differ"]
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}: keys {sorted(set(a) ^ set(b))}"] if a.keys() != b.keys() else []
        for key in a.keys() & b.keys():
            out += _differences(a[key], b[key], f"{path}.{key}")
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}: {len(a)} / {len(b)} items"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _differences(x, y, f"{path}[{i}]")]
    if type(a) is not type(b):
        return [f"{path}: {type(a).__name__} / {type(b).__name__}"]
    if isinstance(a, float) and a != a and b != b:
        return []
    return [] if a == b else [f"{path}: {a!r} / {b!r}"]


@pytest.fixture(scope="module")
def scene():
    return build_scene(blocks=3)


@pytest.fixture(scope="module")
def runs(scene):
    """The step from nothing every lay, then with the relay; and the relays
    the second run was given."""
    patch = pytest.MonkeyPatch()
    try:
        patch.setattr(hg, "_lay_road_bed", _lay_from_nothing)
        reference = run_bed_step(scene)
        patch.undo()
        relays = []
        build = road_bed.build_road_bed

        def watched(*args, **kwargs):
            relays.append(kwargs.get("relay"))
            return build(*args, **kwargs)

        patch.setattr(road_bed, "build_road_bed", watched)
        relayed = run_bed_step(scene)
    finally:
        patch.undo()
    return reference, relayed, relays


class TestTheSceneHoldsWhatIsCarried:
    """Presence first: a relay over an empty scene carries nothing."""

    def test_the_bed_is_laid_three_times(self, runs):
        _, relayed, relays = runs
        assert len(relays) >= 3
        assert relayed.stats["buildings_kept_their_ground"] > 10

    def test_every_lay_after_the_first_reads_the_relay(self, runs):
        _, _, relays = runs
        assert all(relay is relays[0] for relay in relays) and relays[0] is not None
        assert relays[0].reused == len(relays) - 1
        assert relays[0].base is not None and relays[0].ground is not None
        assert relays[0].entrances and relays[0].field_points

    def test_the_geometry_under_the_decks_is_read_again(self, runs):
        """One entry per deck span and way under it, however many lays (a
        deck seated otherwise by a later lay would add its own)."""
        reference, _, relays = runs
        under = sum(
            (len(p.joints) - 1) * sum("line" in u for u in p.under)
            for p in reference.bridges if p.height_a is not None
        )
        assert under >= 1 and len(relays) >= 3
        assert under <= len(relays[0].decks) < under * len(relays)

    def test_roads_ditches_junctions_and_path_strips(self, scene, runs):
        reference, _, _ = runs
        stats = reference.stats
        assert sum(bool(f["properties"].get(ROAD_DITCH_PROP)) for f in scene.roads["features"]) > 10
        assert stats["roads"] > 50 and stats["junctions_joined"] > 30
        assert stats["ditch_roads"] > 10 and stats["ditch_cells"] > 10_000
        assert stats["path_strips"] > 0 and stats["field_ditch_cells"] > 500
        assert reference.ditch.any() and reference.flat.any() and reference.street_flat.any()
        assert any(e["kind"] == "way" for e in reference.entrances)
        assert reference.field_out["mask"].any()

    def test_bridges_one_of_them_held_at_one_end_and_one_over_a_road(self, runs):
        reference, _, _ = runs
        plans = [p for p in reference.bridges if p.height_a is not None]
        assert len(plans) >= 3
        # A deck no road meets at one end: seat_bridges lays its spans again
        # from the held end, reading the plan as the lay before left it.
        assert any(p.end_roads[0] != p.end_roads[1] for p in plans)
        assert any("line" in u for p in plans for u in p.under)
        assert reference.stats["bridges"]["cut_cells"] > 0
        assert reference.stats["bridges"]["lifted"] >= 1

    def test_a_railway_a_ford_and_stream_crossings(self, runs):
        reference, _, _ = runs
        assert reference.stats["rail"]["level_crossings_joined"] >= 2
        assert reference.stats["fords"]["shaped"] >= 1 and reference.field_out["fords"]
        assert len(reference.crossings) >= 2 and reference.open_mask.any()

    def test_the_bed_moved_the_ground(self, scene, runs):
        reference, _, _ = runs
        assert reference.stats["share_of_terrain"] > 0.05
        assert np.abs(reference.bedded - scene.terrain).max() > 1.0


class TestTheRelayedBedIsTheBedFromNothing:
    def test_the_heightmap(self, runs):
        reference, relayed, _ = runs
        assert relayed.bedded.dtype == reference.bedded.dtype
        assert relayed.bedded.tobytes() == reference.bedded.tobytes()

    def test_the_stats_and_their_rasters(self, runs):
        reference, relayed, _ = runs
        assert _differences(reference.stats, relayed.stats) == []
        for name in ("flat", "street_flat", "ditch"):
            assert _differences(getattr(reference, name), getattr(relayed, name), name) == []

    def test_the_entrances_the_fords_and_the_field_ditches(self, runs):
        reference, relayed, _ = runs
        assert len(reference.entrances) > 20
        assert _differences(reference.entrances, relayed.entrances) == []
        assert _differences(reference.field_out, relayed.field_out) == []

    def test_the_bridge_plans_as_the_last_lay_left_them(self, runs):
        reference, relayed, _ = runs
        assert _differences(reference.bridges, relayed.bridges) == []

    def test_the_comparison_sees_a_difference(self, runs):
        """The guard on the guard: one height moved by one bit is found."""
        reference, _, _ = runs
        moved = reference.bedded.copy()
        moved[10, 10] = np.nextafter(moved[10, 10], np.float32(np.inf))
        assert _differences(reference.bedded, moved, "bedded") == ["bedded: arrays differ"]
        assert _differences({"a": [1.0, (2, 3)]}, {"a": [1.0, (2, 4)]}) == [".a[1][1]: 3 / 4"]


class TestTheRelay:
    def _bed(self, scene, relay, terrain=None, **kwargs):
        return road_bed.build_road_bed(
            scene.terrain if terrain is None else terrain, scene.roads, scene.transformer, CELL,
            protect_mask=scene.water, relay=relay, **kwargs,
        )

    def test_a_later_lay_gets_its_own_list_of_entrances(self, scene):
        relay = road_bed.BedRelay()
        _, first = self._bed(scene, relay)
        _, second = self._bed(scene, relay)
        assert relay.reused == 1 and first["entrances"]
        assert first["entrances"] == second["entrances"]
        second["entrances"][0]["x"] = None
        _, third = self._bed(scene, relay)
        assert third["entrances"] == first["entrances"]

    def test_other_inputs_start_it_again(self, scene):
        """Another terrain is another bed: nothing of the first is read."""
        relay = road_bed.BedRelay()
        self._bed(scene, relay)
        lower = scene.terrain - np.float32(7.0)
        relayed, _ = self._bed(scene, relay, terrain=lower)
        assert relay.reused == 0
        fresh, _ = self._bed(scene, None, terrain=lower)
        assert relayed.tobytes() == fresh.tobytes()
        assert relayed.tobytes() != self._bed(scene, None)[0].tobytes()      # the control

    def test_what_is_carried_cannot_be_written(self, scene):
        relay = road_bed.BedRelay()
        self._bed(scene, relay)
        keep, lay, water, dry, pieces, own, _, _ = relay.base
        for array in (keep, water, dry, pieces[0].x, pieces[0].natural, pieces[0].weight):
            assert not array.flags.writeable
        # A lay's own profile is its own: writing it leaves the next lay's alone.
        before = own[0][0].copy()
        pieces[0].profile[:] = 0.0
        assert np.array_equal(own[0][0], before)


def _needing_their_ground_as_it_was(natural, shaped, buildings, transformer, cell_size_m):
    """``building_pads.buildings_needing_their_ground`` before it kept the
    natural seats and left the unchanged windows' rises unread."""
    import math

    from services import building_pads as bp

    height, width = natural.shape
    out = []
    for building in buildings:
        placed = bp.place_building(building, transformer)
        if placed is None or not placed.prefab:
            continue
        half = placed.half_size
        foundation, floor = bp._seat(placed.prefab)
        relative = bp.BUILDING_PREFAB_RELATIVE_Y.get(placed.prefab)
        if half is None or foundation is None or relative is None:
            continue
        reach = math.hypot(half[0], half[1]) + max(bp.BUILDING_PAD_GROW_M, 2.0 * cell_size_m)
        window = bp._window(placed, reach, cell_size_m, width, height)
        if window is None:
            continue
        rows, cols, _, under = bp._box_fields(placed, half, window, cell_size_m, height)
        if not under.any():
            continue
        ref_x, ref_z = placed.origin if relative else (placed.centre_x, placed.centre_z)
        plan = bp._Plan(
            building=building, placed=placed, half=half, reach=reach,
            rows=rows, cols=cols, under=under, stand=under, free=under,
            ref=(ref_x / cell_size_m, (height - 1) - ref_z / cell_size_m),
            foundation=foundation, gap_before=0.0, floor=floor,
            inside=bp._inside(placed, half, rows, cols, cell_size_m, height),
        )
        before, after = bp._gap(natural, plan), bp._gap(shaped, plan)
        rise_before, rise_after = bp._rise(natural, plan), bp._rise(shaped, plan)
        if (
            after > max(before, 0.0) + 1e-6
            or before > -bp.BUILDING_PAD_CLEARANCE_M
            or after > -bp.BUILDING_PAD_CLEARANCE_M
            or rise_after > max(rise_before, 0.0) + bp._RISE_EPS_M
        ):
            out.append(building)
    return out


class TestWhichBuildingsNeedTheirGround:
    """``buildings_needing_their_ground`` asked round after round: the
    natural seats kept, the kept buildings skipped, and the ground inside a
    box read only where the bed changed it."""

    @pytest.fixture(scope="class")
    def beds(self, scene):
        """The bed with no regard for buildings, and the bed round the
        buildings that one harms."""
        from services.building_pads import building_ground_masks

        def bed(masks=None):
            return road_bed.build_road_bed(
                scene.terrain, scene.roads, scene.transformer, CELL,
                protect_mask=scene.water, building_masks=masks,
            )[0]

        first = bed()
        harmed = _needing_their_ground_as_it_was(
            scene.terrain, first, scene.buildings, scene.transformer, CELL)
        second = bed(building_ground_masks(harmed, scene.transformer, scene.shape, CELL))
        return first, harmed, second

    def test_the_scene_has_every_kind_of_building(self, scene, beds):
        from services import building_pads as bp

        first, harmed, second = beds
        assert 20 < len(harmed) < len(scene.buildings) - 10
        # Some stand where the bed never comes, some where it does.
        untouched = touched = 0
        for building in scene.buildings:
            placed = bp.place_building(building, scene.transformer)
            window = bp._window(placed, 12.0, CELL, scene.shape[1], scene.shape[0])
            same = np.array_equal(scene.terrain[window[0], window[1]], first[window[0], window[1]])
            untouched += same
            touched += not same
        assert untouched > 10 and touched > 10
        # The second bed harms a building the first did not.
        again = _needing_their_ground_as_it_was(
            scene.terrain, second, scene.buildings, scene.transformer, CELL)
        assert [b for b in again if all(b is not h for h in harmed)]

    def test_the_same_buildings_in_the_same_order(self, scene, beds):
        from services.building_pads import buildings_needing_their_ground

        first, harmed, second = beds
        for shaped in (first, second):
            reference = _needing_their_ground_as_it_was(
                scene.terrain, shaped, scene.buildings, scene.transformer, CELL)
            got = buildings_needing_their_ground(
                scene.terrain, shaped, scene.buildings, scene.transformer, CELL)
            assert len(got) == len(reference) and all(a is b for a, b in zip(got, reference))

    def test_round_after_round_with_the_seats_kept_and_the_kept_skipped(self, scene, beds):
        from services.building_pads import NaturalSeats, buildings_needing_their_ground

        first, harmed, second = beds
        seats = NaturalSeats(scene.terrain)
        seen: set[int] = set()
        for shaped in (first, second, second):
            reference = [
                b for b in _needing_their_ground_as_it_was(
                    scene.terrain, shaped, scene.buildings, scene.transformer, CELL)
                if id(b) not in seen
            ]
            got = buildings_needing_their_ground(
                scene.terrain, shaped, scene.buildings, scene.transformer, CELL,
                seats=seats, skip=seen,
            )
            assert len(got) == len(reference) and all(a is b for a, b in zip(got, reference))
            seen.update(id(b) for b in got)
        assert len(seats.gap) > 50 and len(seats.rise) > 10
        assert len(seats.rise) < len(seats.gap)            # the untouched were not read

    def test_seats_of_another_terrain_are_not_read(self, scene, beds):
        from services.building_pads import NaturalSeats, buildings_needing_their_ground

        first, harmed, _ = beds
        seats = NaturalSeats(scene.terrain)
        buildings_needing_their_ground(
            scene.terrain, first, scene.buildings, scene.transformer, CELL, seats=seats)
        # On level ground no house needs a pad: the seats of the first
        # terrain would say most of them do.
        level = np.full_like(scene.terrain, 50.0)
        reference = _needing_their_ground_as_it_was(
            level, level, scene.buildings, scene.transformer, CELL)
        got = buildings_needing_their_ground(
            level, level, scene.buildings, scene.transformer, CELL, seats=seats)
        assert harmed and reference == []                                     # the control
        assert got == []


def _field_ditches_as_they_were(work, lines, keep, apron, allowed, size, cell_size_m, touched):
    """``road_bed._cut_field_ditches`` before it read every line's ground in
    one go and kept the smoothed bottoms: line by line, smoothed every time."""
    import math

    from scipy import ndimage
    from scipy.spatial import cKDTree

    from config.field_ditches import (
        FIELD_DITCH_DEPTH_M, FIELD_DITCH_SMOOTH_M, FIELD_DITCH_STATION_M,
    )
    from config.roads import ROAD_DITCH_BOTTOM_M, ROAD_DITCH_MIN_CUT_M, ROAD_DITCH_OUTER_M
    from services.utils.terrain_surface import sample_surface_local

    shape = work.shape
    rows, cols = shape
    width_m, depth_m = size
    sx, sz, low = [], [], []
    for line in lines or []:
        length = float(line.length)
        if length <= 0.0:
            continue
        n = max(2, int(math.ceil(length / FIELD_DITCH_STATION_M)) + 1)
        along = np.linspace(0.0, length, n)
        pts = np.array([line.interpolate(a).coords[0] for a in along], dtype=np.float64)
        ground = sample_surface_local(work, pts[:, 0], pts[:, 1], size)
        ok = np.isfinite(ground)
        if not ok.any():
            continue
        ground = np.where(ok, ground, np.nanmean(ground[ok]))
        step = length / (n - 1)
        ground = ndimage.gaussian_filter1d(ground, FIELD_DITCH_SMOOTH_M / step, mode="nearest")
        sx.append(pts[:, 0])
        sz.append(pts[:, 1])
        low.append(ground - FIELD_DITCH_DEPTH_M)
    if not sx:
        return None
    sx, sz, low = np.concatenate(sx), np.concatenate(sz), np.concatenate(low)
    floor, wall = ROAD_DITCH_BOTTOM_M / 2.0, ROAD_DITCH_OUTER_M
    reach = floor + wall
    near = np.zeros(shape, dtype=bool)
    col = np.rint(sx / width_m * (cols - 1)).astype(np.int64)
    row = np.rint((rows - 1) - sz / depth_m * (rows - 1)).astype(np.int64)
    inside = (col >= 0) & (col < cols) & (row >= 0) & (row < rows)
    near[row[inside], col[inside]] = True
    near = ndimage.binary_dilation(near, iterations=int(math.ceil(reach / cell_size_m)) + 1)
    if keep is not None:
        near &= keep > 0
    if allowed is not None:
        near &= allowed > 0
    if apron is not None:
        near &= ~apron
    cut = np.zeros(shape, dtype=bool)
    if not near.any():
        return cut
    tree = cKDTree(np.column_stack([sx, sz]))
    rr, cc = np.nonzero(near)
    points = np.column_stack([
        cc * (width_m / (cols - 1)),
        ((rows - 1) - rr) * (depth_m / (rows - 1)),
    ])
    dist, station = tree.query(points, distance_upper_bound=reach)
    hit = np.isfinite(dist)
    rr, cc, station, dist = rr[hit], cc[hit], station[hit], dist[hit]
    ground = work[rr, cc].astype(np.float64)
    bottom = low[station]
    target = np.where(dist <= floor, bottom, bottom + (ground - bottom) * ((dist - floor) / wall))
    target = np.minimum(target, ground)
    depth = np.ones(len(rr))
    if keep is not None:
        depth *= keep[rr, cc]
    if allowed is not None:
        depth *= allowed[rr, cc]
    final = ground + (target - ground) * depth
    dug = final < ground
    rr, cc, final, ground = rr[dug], cc[dug], final[dug], ground[dug]
    work[rr, cc] = final.astype(np.float32)
    touched[rr, cc] = True
    cut[rr, cc] = (ground - final) >= ROAD_DITCH_MIN_CUT_M
    return cut


class TestTheFieldDitchesBottoms:
    """``_cut_field_ditches`` reads the ground along every line at once and
    takes a line's smoothed bottom over from the lay before where the ground
    it reads is the same. The cut is the one of smoothing every line."""

    SHAPE, CELL_M = (260, 300), 2.0

    def _site(self, seed=1):
        from scipy import ndimage
        from shapely.geometry import LineString

        rng = np.random.default_rng(seed)
        rows, cols = self.SHAPE
        size = ((cols - 1) * self.CELL_M, (rows - 1) * self.CELL_M)
        work = (40.0 + ndimage.gaussian_filter(rng.normal(0.0, 30.0, self.SHAPE), 6)).astype(np.float32)
        work[200:230, 240:280] = np.nan                  # a hole in the elevation model
        lines = []
        for _ in range(14):
            start = rng.uniform(20.0, [size[0] - 20.0, size[1] - 20.0], 2)
            pts = start + np.cumsum(rng.normal(0.0, 45.0, (int(rng.integers(2, 6)), 2)), axis=0)
            lines.append(LineString(np.vstack([start, pts])))
        lines.append(LineString([(30.0, 30.0), (30.0, 30.0)]))             # no length
        lines.append(LineString([(492.0, 70.0), (540.0, 100.0)]))          # all of it in the hole
        lines.append(LineString([(430.0, 90.0), (560.0, 90.0)]))           # part of it
        lines.append(LineString([(-80.0, 200.0), (60.0, 260.0)]))          # in over the edge
        keep = np.ones(self.SHAPE, dtype=np.float32)
        keep[:, 100:112] = 0.0
        keep[:, 112:114] = 0.5
        allowed = np.ones(self.SHAPE, dtype=np.float32)
        allowed[120:150, :] = 0.25
        apron = np.zeros(self.SHAPE, dtype=bool)
        apron[60:75, 30:60] = True
        return work, lines, keep, apron, allowed, size

    def _cut(self, fn, site, **kwargs):
        work, lines, keep, apron, allowed, size = site
        work = work.copy()
        touched = np.zeros(work.shape, dtype=bool)
        cut = fn(work, lines, keep, apron, allowed, size, self.CELL_M, touched, **kwargs)
        return work, touched, cut

    @staticmethod
    def _same(got, want):
        for a, b in zip(got, want):
            assert a.dtype == b.dtype and a.tobytes() == b.tobytes()

    def test_the_site_is_cut(self):
        site = self._site()
        work, touched, cut = self._cut(_field_ditches_as_they_were, site)
        assert cut.sum() > 3000 and touched.sum() > cut.sum()
        lowered = site[0] - work
        assert np.nanmax(lowered) > 0.6
        assert 0.0 < lowered[130:140][touched[130:140]].max() < 0.5       # where it is allowed a quarter
        assert not touched[:, 100:112].any() and not touched[60:75, 30:60].any()
        assert touched[210:218, 216:238].any()                            # beside the hole, on the line into it

    @pytest.mark.parametrize("masks", [True, False])
    def test_the_same_cut(self, masks):
        site = self._site()
        if not masks:
            site = (site[0], site[1], None, None, None, site[5])
        want = self._cut(_field_ditches_as_they_were, site)
        self._same(self._cut(road_bed._cut_field_ditches, site), want)
        stations, smoothed = {}, {}
        self._same(self._cut(road_bed._cut_field_ditches, site, stations=stations, smoothed=smoothed), want)
        assert len(stations) == len(site[1]) - 1 and len(smoothed) == len(stations)
        assert sum(low is None for _, low in smoothed.values()) == 1      # the line in the hole

    def test_a_later_lay_takes_over_the_bottoms_of_unchanged_ground(self, monkeypatch):
        from scipy import ndimage

        site = self._site()
        stations, smoothed = {}, {}
        self._cut(road_bed._cut_field_ditches, site, stations=stations, smoothed=smoothed)
        calls = []
        real = ndimage.gaussian_filter1d

        def counted(*args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)

        monkeypatch.setattr(road_bed.ndimage, "gaussian_filter1d", counted)
        want = self._cut(_field_ditches_as_they_were, site)
        smoothed_all = len(calls)
        assert smoothed_all == len(site[1]) - 2
        # The same ground: nothing is smoothed again.
        del calls[:]
        self._same(self._cut(road_bed._cut_field_ditches, site, stations=stations, smoothed=smoothed), want)
        assert calls == []
        # A lay that moved the ground under some of the lines: those are
        # smoothed again, the others taken over, and the cut is the one of
        # smoothing them all on that ground.
        moved = site[0].copy()
        moved[80:130, 150:220] -= np.float32(1.25)
        other = (moved,) + site[1:]
        want = self._cut(_field_ditches_as_they_were, other)
        del calls[:]
        got = self._cut(road_bed._cut_field_ditches, other, stations=stations, smoothed=smoothed)
        assert 0 < len(calls) < smoothed_all
        self._same(got, want)
        assert got[0].tobytes() != self._cut(_field_ditches_as_they_were, site)[0].tobytes()   # the control
