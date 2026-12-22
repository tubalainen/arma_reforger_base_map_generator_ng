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
