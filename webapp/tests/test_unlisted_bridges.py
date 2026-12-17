"""#570: a bridge on a way whose `highway` value is not in the road list.

#563 was one (`highway=road`, two bridges over the E18 on the Lanna map),
found only because the owner saw two road ends at a motorway bank in Play.
The road query now also asks for those bridge ways, builds none of them, and
says so: the job log, `roads.unlisted_bridges` in metadata.json, and a note
in SETUP_GUIDE.md.
"""

from __future__ import annotations

import asyncio
import re

from services import osm_service
from services.osm_service import (
    _ROAD_SET,
    build_overpass_query,
    is_unlisted_bridge,
    split_elements_by_category,
    unlisted_bridge_summary,
)

BBOX = {"south": 59.30, "west": 18.02, "north": 59.34, "east": 18.10}


class _Job:
    def __init__(self):
        self.logs: list[tuple[str, str]] = []
        self.unlisted_bridges = None

    def add_log(self, message, level="info"):
        self.logs.append((level, message))


def _way(osm_id, points=((18.05, 59.31), (18.06, 59.32)), **tags):
    return {"type": "way", "id": osm_id, "tags": tags,
            "geometry": [{"lon": lon, "lat": lat} for lon, lat in points]}


# As the Stockholm box (59.30-59.34 N, 18.02-18.10 E) returned them on
# 2026-12-17: two footbridge stairs, a pedestrian square on a bridge, a
# proposed bridge and a skyway corridor, between a listed road, a listed
# footbridge and a pedestrian street bridge (Riksbron), which #584 builds.
LISTED_ROAD = _way(1, highway="residential")
LISTED_BRIDGE = _way(2, highway="footway", bridge="yes")
STEPS = _way(11, highway="steps", bridge="yes")
STEPS_2 = _way(12, highway="steps", bridge="yes")
# #584: a pedestrian street is a road; a pedestrian square (area=yes) on a
# bridge is not, and is still reported (way 1275345661 in Stockholm).
PEDESTRIAN = _way(13, highway="pedestrian", bridge="viaduct", area="yes")
PEDESTRIAN_STREET = _way(14, highway="pedestrian", bridge="yes", name="Riksbron")
PROPOSED = _way(21, highway="proposed", bridge="yes")
CORRIDOR = _way(22, highway="corridor", bridge="yes")
NOT_A_BRIDGE = _way(31, highway="steps", bridge="no")
STEPS_NO_BRIDGE = _way(32, highway="steps")
STEPS_TUNNEL = _way(33, highway="steps", tunnel="yes")
RAILWAY_BRIDGE = _way(34, railway="rail", bridge="yes")
NODE = {"type": "node", "id": 35, "tags": {"highway": "steps", "bridge": "yes"}}

STOCKHOLM = [LISTED_ROAD, LISTED_BRIDGE, STEPS, STEPS_2, PEDESTRIAN, PROPOSED, CORRIDOR,
             NOT_A_BRIDGE, STEPS_NO_BRIDGE, STEPS_TUNNEL, RAILWAY_BRIDGE, NODE,
             PEDESTRIAN_STREET]


class TestTheRoadQueryAsksForThem:
    def _guard(self, query: str) -> str:
        found = [s for s in query.split(";") if '"highway"!~' in s]
        assert len(found) == 1, found
        return found[0]

    def test_a_selector_for_bridges_on_unlisted_values(self):
        guard = self._guard(build_overpass_query(BBOX, ["roads"]))
        # The key first: `!~` alone also matches a way with no highway tag.
        assert re.search(r'way\["highway"\]\["highway"!~"\^\((.*)\)\$"\]\["bridge"\]\["bridge"!="no"\]', guard)

    def test_its_list_is_the_road_list(self):
        guard = self._guard(build_overpass_query(BBOX, ["roads"]))
        values = re.search(r'"highway"!~"\^\((.*?)\)\$"', guard).group(1)
        assert set(values.split("|")) == _ROAD_SET

    def test_it_rides_in_the_merged_query(self):
        query = build_overpass_query(BBOX, osm_service.ALL_CATEGORIES)
        self._guard(query)
        assert query.count("out body geom;") == 1

    def test_tunnels_are_not_asked_for(self):
        # A road in a tunnel is left out of the map anyway (#396).
        assert '"tunnel"' not in build_overpass_query(BBOX, ["roads"])


class TestWhichWaysCount:
    def test_mirrors_the_selector(self):
        counted = [e["id"] for e in STOCKHOLM if is_unlisted_bridge(e)]
        assert counted == [11, 12, 13, 21, 22]

    def test_none_of_them_is_built(self):
        roads = split_elements_by_category(STOCKHOLM)["roads"]
        assert [e["id"] for e in roads] == [1, 2, 14]


class TestSummary:
    def test_counts_by_value_with_the_ids(self):
        summary = unlisted_bridge_summary(STOCKHOLM)
        assert summary["fetched"] is True
        assert summary["ways"] == 3
        assert summary["by_value"] == {"steps": 2, "pedestrian": 1}
        assert summary["osm_ids"] == {"steps": [11, 12], "pedestrian": [13]}

    def test_values_left_out_on_purpose_are_only_counted(self):
        summary = unlisted_bridge_summary(STOCKHOLM)
        assert summary["left_out_on_purpose"] == {"corridor": 1, "proposed": 1}
        assert "proposed" not in summary["by_value"]
        assert "corridor" not in summary["osm_ids"]

    def test_a_way_listed_twice_counts_once(self):
        assert unlisted_bridge_summary([STEPS, STEPS])["by_value"] == {"steps": 1}

    def test_ids_are_capped_and_the_rest_said(self):
        from config.roads import ROAD_UNLISTED_BRIDGE_MAX_IDS as cap

        ways = [_way(100 + i, highway="steps", bridge="yes") for i in range(cap + 5)]
        summary = unlisted_bridge_summary(ways)
        assert summary["by_value"] == {"steps": cap + 5}
        assert len(summary["osm_ids"]["steps"]) == cap
        assert osm_service.unlisted_bridge_text(summary).endswith(" and 5 more)")

    def test_text(self):
        text = osm_service.unlisted_bridge_text(unlisted_bridge_summary(STOCKHOLM))
        assert text == "steps 2 (ways 11, 12), pedestrian 1 (way 13)"


def _payload(elements):
    return {"osm3s": {"timestamp_osm_base": "2026-12-17T06:00:00Z"}, "elements": elements}


class TestTheFetchReportsThem:
    def _fetch(self, monkeypatch, categories, answers):
        """``answers``: what each successive query gets (None = every mirror failed)."""
        queries = []

        async def fake_query(query, **kwargs):
            queries.append(query)
            return answers[min(len(queries), len(answers)) - 1]

        monkeypatch.setattr(osm_service, "_run_overpass_query", fake_query)
        job = _Job()
        result = asyncio.run(osm_service.fetch_categories(BBOX, categories, job, []))
        return job, result, queries

    def test_merged_query(self, monkeypatch):
        job, result, queries = self._fetch(monkeypatch, ["roads", "buildings"], [_payload(STOCKHOLM)])
        assert len(queries) == 1
        built = [f["properties"]["osm_id"] for f in result["roads"]["features"]]
        assert built == [1, 2, 14]
        assert job.unlisted_bridges["by_value"] == {"steps": 2, "pedestrian": 1}
        warnings = [m for level, m in job.logs if level == "warning"]
        assert len(warnings) == 1
        assert "3 bridge(s)" in warnings[0]
        assert "steps 2 (ways 11, 12), pedestrian 1 (way 13)" in warnings[0]
        assert "proposed" not in warnings[0] and "corridor" not in warnings[0]

    def test_per_category_fallback_reports_and_builds_none(self, monkeypatch):
        # The merged query fails; the road query alone hands its elements
        # straight to the road processor, which builds whatever it is given.
        job, result, queries = self._fetch(
            monkeypatch, ["roads", "buildings"], [None, _payload(STOCKHOLM), _payload([])])
        assert len(queries) == 3
        built = [f["properties"]["osm_id"] for f in result["roads"]["features"]]
        assert built == [1, 2, 14]
        assert job.unlisted_bridges["by_value"] == {"steps": 2, "pedestrian": 1}

    def test_a_clean_map_says_none_and_warns_nothing(self, monkeypatch):
        job, _, _ = self._fetch(monkeypatch, ["roads"], [_payload([LISTED_ROAD, LISTED_BRIDGE])])
        assert job.unlisted_bridges == {"fetched": True, "ways": 0, "by_value": {},
                                        "osm_ids": {}, "left_out_on_purpose": {}}
        assert not [m for level, m in job.logs if level == "warning"]

    def test_only_values_left_out_on_purpose_warn_nothing(self, monkeypatch):
        job, _, _ = self._fetch(monkeypatch, ["roads"], [_payload([LISTED_ROAD, PROPOSED, CORRIDOR])])
        assert job.unlisted_bridges["ways"] == 0
        assert job.unlisted_bridges["left_out_on_purpose"] == {"corridor": 1, "proposed": 1}
        assert not [m for level, m in job.logs if level == "warning"]

    def test_a_query_without_roads_checks_nothing(self, monkeypatch):
        # Sweden's water fallback: the selector was not in it, so it must
        # not state "none".
        job, _, _ = self._fetch(monkeypatch, ["water"], [_payload(STOCKHOLM)])
        assert job.unlisted_bridges is None

    def test_a_failed_road_query_checks_nothing(self, monkeypatch):
        job, _, _ = self._fetch(monkeypatch, ["roads"], [None])
        assert job.unlisted_bridges is None


def _minimal_metadata(**extra) -> dict:
    from services.map_generator import build_metadata

    return build_metadata(
        polygon_coords=[[0, 0], [1, 0], [1, 1], [0, 1]],
        options={},
        country_info={"bbox": {"south": 0, "north": 1, "west": 0, "east": 1},
                      "countries": ["SE"], "primary_country": "SE", "crs": "EPSG:3006"},
        elevation_result={"source": "Lantmäteriet STAC Höjd (1 m)", "resolution_m": 1},
        heightmap_result={"dimensions": "2049x2049", "terrain_grid_size": "2048x2048",
                          "terrain_size_m": 4096, "grid_cell_size_m": 2.0, "min_elevation": 0,
                          "max_elevation": 100, "height_scale": 0.03125,
                          "dialog_height_scale": 0.03125, "height_offset": 0},
        surface_result={"mask_count": 1, "surfaces": ["grass"]},
        road_result={"stats": {"total": 4, "by_surface": {"asphalt": 4}, "by_type": {}}},
        features={"summary": {}},
        **extra,
    )


class TestMetadata:
    def test_the_counts_are_written(self):
        summary = unlisted_bridge_summary(STOCKHOLM)
        meta = _minimal_metadata(unlisted_bridges=summary)
        assert meta["roads"]["unlisted_bridges"] == summary
        assert meta["roads"]["unlisted_bridges"]["by_value"] == {"steps": 2, "pedestrian": 1}

    def test_no_road_query_is_not_none_found(self):
        assert _minimal_metadata()["roads"]["unlisted_bridges"] == {"fetched": False}

    def test_the_job_carries_them_to_the_metadata(self):
        # The orchestrator hands the job's count to build_metadata; a full
        # generation is too heavy for a unit test (the real run in the PR's
        # body checks the file itself), so the wiring is read from the source.
        import inspect

        from services import map_generator

        src = inspect.getsource(map_generator)
        assert src.count("metadata = build_metadata(") == 1
        assert src.count('unlisted_bridges=getattr(job, "unlisted_bridges", None),') == 1
        assert "self.unlisted_bridges: Optional[dict] = None" in inspect.getsource(
            map_generator.MapGenerationJob.__init__)


class TestSetupGuide:
    def _phase(self, unlisted, road_count=4):
        from services.setup_guide_generator import SetupGuideGenerator

        meta = _minimal_metadata(unlisted_bridges=unlisted)
        meta["roads"]["total_segments"] = road_count
        return SetupGuideGenerator("TestMap", meta)._phase_roads()

    def test_the_note_names_each_bridge(self):
        phase = self._phase(unlisted_bridge_summary(STOCKHOLM))
        assert "**3 bridge(s) in OpenStreetMap were not built.**" in phase
        assert "steps 2 (ways 11, 12), pedestrian 1 (way 13)" in phase

    def test_no_note_on_a_clean_map(self):
        assert "were not built" not in self._phase(unlisted_bridge_summary([LISTED_ROAD]))
        assert "were not built" not in self._phase(None)

    def test_no_note_for_values_left_out_on_purpose(self):
        assert "were not built" not in self._phase(unlisted_bridge_summary([PROPOSED, CORRIDOR]))

    def test_the_note_on_a_map_without_built_roads(self):
        phase = self._phase(unlisted_bridge_summary([STEPS]), road_count=0)
        assert "## Phase 6: Roads (Skipped)" in phase
        assert "**1 bridge(s) in OpenStreetMap were not built.**" in phase
        assert "steps 1 (way 11)" in phase
