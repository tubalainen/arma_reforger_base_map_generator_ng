"""Tests for Overpass mirror selection, payload validation and query merging."""

from __future__ import annotations

import asyncio

from services.osm_service import (
    ALL_CATEGORIES,
    _accept_overpass_payload,
    _is_valid_iso_timestamp,
    _pool_for_country,
    _process_road_elements,
    _rank_mirrors,
    build_overpass_query,
    build_sign_query,
    parse_slot_budget,
    probe_overpass_mirrors,
    resolve_unknown_road_classes,
    split_elements_by_category,
)


class TestIsValidIsoTimestamp:
    """The signal that distinguishes a healthy mirror from a broken one (issue #131)."""

    def test_accepts_real_overpass_timestamp(self):
        assert _is_valid_iso_timestamp("2026-05-20T15:27:44Z")

    def test_accepts_timestamp_without_trailing_z(self):
        assert _is_valid_iso_timestamp("2026-05-20T15:27:44")

    def test_rejects_bare_integer_counter(self):
        # The exact corruption observed from overpass.osm.ch.
        assert not _is_valid_iso_timestamp("114329")

    def test_rejects_empty_string(self):
        assert not _is_valid_iso_timestamp("")

    def test_rejects_non_string(self):
        assert not _is_valid_iso_timestamp(None)


class TestRankMirrors:
    """Probe results must order healthy mirrors fastest-first, broken ones last."""

    def test_healthy_sorted_by_ascending_latency(self):
        results = [
            ("https://a/api", True, 2.0),
            ("https://b/api", True, 0.5),
            ("https://c/api", True, 1.0),
        ]
        assert _rank_mirrors(results) == [
            "https://b/api",
            "https://c/api",
            "https://a/api",
        ]

    def test_unhealthy_demoted_to_back_in_pool_order(self):
        results = [
            ("https://a/api", False, 12.0),
            ("https://b/api", True, 1.5),
            ("https://c/api", False, 0.1),
            ("https://d/api", True, 0.3),
        ]
        # Healthy mirrors (by latency) first, then unhealthy ones in pool order.
        assert _rank_mirrors(results) == [
            "https://d/api",
            "https://b/api",
            "https://a/api",
            "https://c/api",
        ]

    def test_all_unhealthy_preserves_pool_order(self):
        results = [
            ("https://a/api", False, 12.0),
            ("https://b/api", False, 12.0),
        ]
        assert _rank_mirrors(results) == ["https://a/api", "https://b/api"]

    def test_single_healthy_mirror(self):
        results = [("https://only/api", True, 0.4)]
        assert _rank_mirrors(results) == ["https://only/api"]

    def test_empty_results(self):
        assert _rank_mirrors([]) == []


class TestAcceptOverpassPayload:
    """A 200 OK with valid JSON is not proof of a usable response (issue #168)."""

    def _payload(self, timestamp="2026-08-23T07:44:36Z", elements=(), remark=None):
        result = {
            "osm3s": {"timestamp_osm_base": timestamp},
            "elements": list(elements),
        }
        if remark is not None:
            result["remark"] = remark
        return result

    def test_accepts_normal_response(self):
        ok, _ = _accept_overpass_payload(self._payload(elements=[{"id": 1}]), {})
        assert ok

    def test_accepts_genuinely_empty_area(self):
        # Valid timestamp, no elements, no remark: the bbox really has nothing.
        ok, _ = _accept_overpass_payload(self._payload(), {})
        assert ok

    def test_rejects_soft_error_remark(self):
        ok, reason = _accept_overpass_payload(
            self._payload(remark="runtime error: Query timed out"), {}
        )
        assert not ok and "soft error" in reason

    def test_rejects_non_iso_timestamp_with_no_elements(self):
        # overpass.osm.ch asked about Sweden: it does not hold that extract.
        ok, reason = _accept_overpass_payload(self._payload(timestamp="116600"), {})
        assert not ok and "116600" in reason

    def test_accepts_non_iso_timestamp_when_elements_are_present(self):
        # The same mirror asked about Switzerland returns real data while still
        # reporting a bare sequence number. Data beats metadata.
        ok, _ = _accept_overpass_payload(
            self._payload(timestamp="116600", elements=[{"id": 1}]),
            {"label": "osm.ch", "non_iso_timestamp": True},
        )
        assert ok


class TestParseSlotBudget:
    """Overpass advertises its per-IP concurrency budget on /api/status."""

    def test_reads_advertised_limit(self):
        assert parse_slot_budget("Connected as: 1\nRate limit: 2\n", default=4) == 2

    def test_zero_means_unlimited_but_stays_capped(self):
        # "Rate limit: 0" is no limit; we still cap it so one job can't
        # monopolise a volunteer-run server.
        assert parse_slot_budget("Rate limit: 0\n", default=4) == 4

    def test_advertised_limit_above_default_is_capped(self):
        assert parse_slot_budget("Rate limit: 16\n", default=4) == 4

    def test_missing_field_falls_back_to_default(self):
        assert parse_slot_budget("something else entirely", default=3) == 3

    def test_unparseable_body_falls_back_to_default(self):
        assert parse_slot_budget("", default=2) == 2


class TestPoolForCountry:
    """Regional mirrors hold one country's extract and must be gated on it."""

    def test_planet_pool_is_always_present(self):
        labels = [ep["label"] for ep in _pool_for_country("SE")]
        assert "overpass-api.de" in labels

    def test_regional_mirror_offered_for_its_own_country(self):
        assert "osm.ch" in [ep["label"] for ep in _pool_for_country("CH")]

    def test_regional_mirror_withheld_elsewhere(self):
        # Asking a Swiss-only mirror about Sweden returns 200 OK with zero
        # elements — a silent wrong answer, so it must never be offered.
        for country in ("SE", "NO", "PL", None):
            assert "osm.ch" not in [ep["label"] for ep in _pool_for_country(country)]

    def test_country_code_is_case_insensitive(self):
        assert "osm.ch" in [ep["label"] for ep in _pool_for_country("ch")]

    def test_kumi_is_no_longer_in_the_pool(self):
        # It is a CNAME to overpass.private.coffee; keeping both meant paying
        # two full HTTP timeouts against the same dead host (issue #168).
        urls = " ".join(ep["url"] for ep in _pool_for_country("SE"))
        assert "kumi" not in urls


def _way(osm_id, **tags):
    return {"type": "way", "id": osm_id, "tags": tags}


def _relation(osm_id, **tags):
    return {"type": "relation", "id": osm_id, "tags": tags}


class TestSplitElementsByCategory:
    """The client-side split must reproduce the five separate queries exactly.

    Merging the queries is only safe if the classifier mirrors the Overpass
    selectors it replaced — otherwise feature counts, and with them the
    surface masks, change silently. Verified against live mirrors on two real
    bboxes (33k elements, 446 relations); these cases pin the edges.
    """

    def test_each_category_claims_its_own_selectors(self):
        elements = [
            _way(1, highway="residential"),
            _way(2, natural="water"),
            _relation(3, natural="water"),
            _way(4, waterway="stream"),
            _way(5, natural="coastline"),
            _way(6, natural="wetland"),
            _way(7, natural="wood"),
            _relation(8, landuse="forest"),
            _way(9, natural="scrub"),
            _way(10, building="yes"),
            _relation(11, building="church"),
            _way(12, landuse="farmland"),
            _way(13, leisure="park"),
            _way(14, natural="grassland"),
        ]
        buckets = split_elements_by_category(elements)
        ids = {c: sorted(e["id"] for e in els) for c, els in buckets.items()}
        assert ids["roads"] == [1]
        assert ids["water"] == [2, 3, 4, 5, 6]
        assert ids["forests"] == [7, 8, 9]
        assert ids["buildings"] == [10, 11]
        assert ids["land_use"] == [12, 13, 14]

    def test_element_matching_two_categories_lands_in_both(self):
        # A shop in a retail zone matched both the buildings and the land_use
        # query before the merge, so it must still appear in both.
        buckets = split_elements_by_category([_way(1, building="retail", landuse="retail")])
        assert [e["id"] for e in buckets["buildings"]] == [1]
        assert [e["id"] for e in buckets["land_use"]] == [1]

    def test_highway_values_outside_the_whitelist_are_dropped(self):
        # The selector is an anchored regex, not a bare key test: proposed and
        # construction roads must not become terrain.
        elements = [_way(1, highway="proposed"), _way(2, highway="construction"),
                    _way(3, highway="raceway"), _way(4, highway="motorway")]
        assert [e["id"] for e in split_elements_by_category(elements)["roads"]] == [4]

    def test_landuse_values_outside_the_whitelist_are_dropped(self):
        elements = [_way(1, landuse="grass"), _way(2, landuse="meadow")]
        assert [e["id"] for e in split_elements_by_category(elements)["land_use"]] == [2]

    def test_nodes_are_never_claimed(self):
        # Every selector is way/relation only; `out body geom` still returns
        # nodes for some queries and they must not be processed as features.
        node = {"type": "node", "id": 1, "tags": {"building": "yes", "highway": "residential"}}
        buckets = split_elements_by_category([node])
        assert all(not els for els in buckets.values())

    def test_relation_only_selectors_are_respected(self):
        # `way["leisure"=...]` and `way["natural"~grassland]` have no
        # relation counterpart.
        elements = [_relation(2, leisure="park"), _relation(3, natural="grassland")]
        # #878: mapped rock has one.
        rock = [_relation(4, natural="bare_rock"), _relation(5, natural="scree")]
        assert [e["id"] for e in split_elements_by_category(rock)["land_use"]] == [4, 5]
        buckets = split_elements_by_category(elements)
        assert not buckets["forests"]
        assert not buckets["land_use"]

    def test_scrub_and_heath_relations_are_forests(self):
        # #316: a scrub or heath mapped as a multipolygon is fetched whole.
        elements = [_relation(1, natural="scrub"), _relation(2, natural="heath")]
        buckets = split_elements_by_category(elements)
        assert [e["id"] for e in buckets["forests"]] == [1, 2]

    def test_trees_category_takes_points_rows_and_hedges(self):
        elements = [
            {"type": "node", "id": 1, "tags": {"natural": "tree"}},
            _way(2, natural="tree_row"),
            _way(3, barrier="hedge"),
            _way(4, natural="wood"),
            {"type": "node", "id": 5, "tags": {"natural": "peak"}},
        ]
        buckets = split_elements_by_category(elements)
        assert [e["id"] for e in buckets["trees"]] == [1, 2, 3]
        # A tree row is not a forest area any more (it was closed into a
        # sliver polygon before #316).
        assert [e["id"] for e in buckets["forests"]] == [4]

    def test_untagged_element_matches_nothing(self):
        buckets = split_elements_by_category([{"type": "way", "id": 1}])
        assert all(not els for els in buckets.values())

    def test_restricting_categories_returns_only_those(self):
        buckets = split_elements_by_category(
            [_way(1, highway="residential"), _way(2, building="yes")], ["roads"]
        )
        assert list(buckets) == ["roads"]


class TestBuildOverpassQuery:
    """One query builder feeds both the merged path and the per-category path."""

    def test_merged_query_covers_every_category(self):
        query = build_overpass_query(
            {"south": 1.0, "west": 2.0, "north": 3.0, "east": 4.0}, ALL_CATEGORIES
        )
        for fragment in ('"highway"', '"building"', '"waterway"', '"landuse"="forest"', '"leisure"'):
            assert fragment in query
        # A single union and a single output statement — that is the whole
        # point: one query slot instead of five (issue #168).
        assert query.count("out body geom;") == 1

    def test_single_category_query_excludes_the_others(self):
        query = build_overpass_query({"south": 1.0, "west": 2.0, "north": 3.0, "east": 4.0}, ["roads"])
        assert '"highway"' in query
        assert '"building"' not in query

    def test_bbox_is_emitted_south_west_north_east(self):
        query = build_overpass_query({"south": 1.5, "west": 2.5, "north": 3.5, "east": 4.5}, ["roads"])
        assert "[bbox:1.5,2.5,3.5,4.5]" in query

    def test_timeout_override_is_applied(self):
        query = build_overpass_query(
            {"south": 1.0, "west": 2.0, "north": 3.0, "east": 4.0}, ["roads"], timeout=180
        )
        assert "[timeout:180]" in query


class TestProbeDropsUnhealthyMirrors:
    """Issue #168: the probe's verdict has to actually be enforced."""

    def _probe(self, monkeypatch, verdicts):
        """Run probe_overpass_mirrors with mirror health stubbed by label."""
        async def fake_probe(client, endpoint):
            healthy, latency = verdicts[endpoint["label"]]
            return endpoint, healthy, latency

        monkeypatch.setattr("services.osm_service._probe_one_mirror", fake_probe)
        return asyncio.run(probe_overpass_mirrors(country="SE"))

    def test_unhealthy_mirrors_are_dropped_not_demoted(self, monkeypatch):
        # The reported failure: the probe found 1 of 4 healthy, then the query
        # loop walked the dead ones anyway and burned 2m35s. They stay out of
        # the query passes; #281 keeps them only as a flagged last resort.
        ordered = self._probe(monkeypatch, {
            "overpass-api.de": (True, 0.8),
            "Private.coffee": (False, 12.6),
            "VK Maps": (False, 12.6),
        })
        primary = [ep["label"] for ep in ordered if not ep.get("probe_failed")]
        reserve = [ep["label"] for ep in ordered if ep.get("probe_failed")]
        assert primary == ["overpass-api.de"]
        assert reserve == ["Private.coffee", "VK Maps"]

    def test_healthy_mirrors_are_ordered_fastest_first(self, monkeypatch):
        ordered = self._probe(monkeypatch, {
            "overpass-api.de": (True, 2.0),
            "Private.coffee": (True, 0.3),
            "VK Maps": (True, 1.0),
        })
        assert [ep["label"] for ep in ordered] == ["Private.coffee", "VK Maps", "overpass-api.de"]

    def test_total_probe_failure_falls_back_to_the_whole_pool(self, monkeypatch):
        # A probe-wide failure says more about our network than the mirrors,
        # so nothing is dropped in that case.
        ordered = self._probe(monkeypatch, {
            "overpass-api.de": (False, 12.0),
            "Private.coffee": (False, 12.0),
            "VK Maps": (False, 12.0),
        })
        assert len(ordered) == 3
        assert not any(ep.get("probe_failed") for ep in ordered)


_ROAD_PAYLOAD = {
    "osm3s": {"timestamp_osm_base": "2026-12-05T10:00:00Z"},
    "elements": [{
        "type": "way",
        "id": 1,
        "tags": {"highway": "residential"},
        "geometry": [{"lat": 62.40, "lon": 17.28}, {"lat": 62.41, "lon": 17.29}],
    }],
}


class TestProbeFailedMirrorsAreALastResort:
    """Issue #281: the one probe-healthy mirror 504'd on the real query, the
    mirrors the probe had dropped were never tried, and the map completed
    with 0 roads."""

    # VK Maps passes the probe; the other two fail it — the reported log.
    VERDICTS = {
        "VK Maps": (True, 8.5),
        "overpass-api.de": (False, 0.1),
        "Private.coffee": (False, 0.1),
    }

    def _fetch_roads(self, monkeypatch, answers):
        """Probe with VERDICTS, then fetch roads through the real query loop.

        `answers` maps a mirror label to its payload; any other mirror 504s.
        Returns (probe result, roads FeatureCollection, mirror call order).
        """
        from services import osm_service

        async def fake_probe(client, endpoint):
            healthy, latency = self.VERDICTS[endpoint["label"]]
            return endpoint, healthy, latency

        calls: list[str] = []

        async def fake_try(client, endpoint, query, query_type, http_timeout, job=None):
            calls.append(endpoint["label"])
            payload = answers.get(endpoint["label"])
            if payload is None:
                return None, True  # 504 — the retryable failure from the report
            return payload, False

        async def no_sleep(seconds):
            return None

        monkeypatch.setattr(osm_service, "_probe_one_mirror", fake_probe)
        monkeypatch.setattr(osm_service, "_try_endpoint", fake_try)
        # The on-disk cache would answer a repeat run without touching a mirror.
        monkeypatch.setattr(osm_service.overpass_cache, "load", lambda query: None)
        monkeypatch.setattr(osm_service.overpass_cache, "store", lambda query, payload: None)
        monkeypatch.setattr(osm_service.asyncio, "sleep", no_sleep)

        bbox = {"west": 17.25, "south": 62.38, "east": 17.32, "north": 62.415}

        async def run():
            endpoints = await osm_service.probe_overpass_mirrors(country="SE")
            result = await osm_service.fetch_categories(bbox, ["roads"], None, endpoints)
            return endpoints, result

        endpoints, result = asyncio.run(run())
        return endpoints, result["roads"], calls

    def test_dropped_mirror_answers_after_the_healthy_one_fails(self, monkeypatch):
        endpoints, roads, calls = self._fetch_roads(
            monkeypatch, {"overpass-api.de": _ROAD_PAYLOAD}
        )

        # Presence first: the probe really did drop the two mirrors, so the
        # only way to reach overpass-api.de is the last-resort sweep.
        assert [ep["label"] for ep in endpoints if not ep.get("probe_failed")] == ["VK Maps"]
        assert [ep["label"] for ep in endpoints if ep.get("probe_failed")] == [
            "overpass-api.de", "Private.coffee",
        ]

        # Every pass over the healthy mirror runs before the sweep starts.
        assert calls == ["VK Maps", "VK Maps", "overpass-api.de"]
        assert len(roads["features"]) == 1

    def test_dropped_mirrors_are_not_touched_while_a_healthy_one_answers(self, monkeypatch):
        # #168's guarantee now lives in the query loop: no time spent on
        # probe-failed mirrors unless the healthy ones have all failed.
        _, roads, calls = self._fetch_roads(monkeypatch, {"VK Maps": _ROAD_PAYLOAD})

        assert calls == ["VK Maps"]
        assert len(roads["features"]) == 1


class TestMultipolygonRelationsReachTheFeatures:
    """#318: a relation comes out of the category processing whole, with its
    holes, and an outline that does not close is reported in the job log."""

    class _Job:
        def __init__(self):
            self.logs = []

        def add_log(self, message, level="info"):
            self.logs.append((level, message))

    @staticmethod
    def _way(role, *points):
        return {"type": "way", "role": role,
                "geometry": [{"lon": x, "lat": y} for x, y in points]}

    def _lake(self):
        return {
            "type": "relation", "id": 7, "tags": {"natural": "water", "name": "Lake"},
            "members": [
                self._way("outer", (0, 0), (1, 0), (1, 1)),
                self._way("outer", (1, 1), (0, 1), (0, 0)),
                self._way("inner", (0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6), (0.4, 0.4)),
            ],
        }

    def _broken(self):
        return {
            "type": "relation", "id": 8, "tags": {"natural": "water", "name": "Broken"},
            "members": [self._way("outer", (5, 5), (6, 5), (6, 6))],
        }

    def test_relation_becomes_one_polygon_with_its_hole(self):
        from services.osm_service import _build_feature_collection
        fc = _build_feature_collection("water", [self._lake()])
        lakes = [f for f in fc["features"] if f["properties"]["osm_id"] == 7]
        assert len(lakes) == 1
        geom = lakes[0]["geometry"]
        assert geom["type"] == "Polygon"
        assert len(geom["coordinates"]) == 2          # the shore and the island

    def test_forest_relation_keeps_its_clearing(self):
        from services.osm_service import _build_feature_collection
        rel = self._lake()
        rel["tags"] = {"landuse": "forest"}
        fc = _build_feature_collection("forests", [rel])
        assert len(fc["features"]) == 1
        assert len(fc["features"][0]["geometry"]["coordinates"]) == 2

    def test_an_outline_that_does_not_close_is_left_out_and_logged(self):
        from services.osm_service import _build_feature_collection
        job = self._Job()
        fc = _build_feature_collection("water", [self._lake(), self._broken()], job)
        ids = [f["properties"]["osm_id"] for f in fc["features"]]
        assert 7 in ids                                # presence first
        assert 8 not in ids
        warnings = [m for level, m in job.logs if level == "warning"]
        assert any("Broken" in m and "does not close" in m for m in warnings)

    def test_nothing_is_logged_when_every_outline_closes(self):
        from services.osm_service import _build_feature_collection
        job = self._Job()
        _build_feature_collection("water", [self._lake()], job)
        assert not [m for level, m in job.logs if level == "warning"]


class TestTreeElementsKeepTheirShape:
    """#316: single trees are points, tree rows and hedges are lines."""

    def _geo(self, pts):
        return [{"lon": x, "lat": y} for x, y in pts]

    def test_node_row_and_closed_hedge(self):
        from services.osm_service import _build_feature_collection

        elements = [
            {"type": "node", "id": 1, "lat": 61.1, "lon": 10.4,
             "tags": {"natural": "tree", "genus": "Betula"}},
            {"type": "way", "id": 2, "tags": {"natural": "tree_row"},
             "geometry": self._geo([(10.0, 61.0), (10.001, 61.0), (10.002, 61.001)])},
            {"type": "way", "id": 3, "tags": {"barrier": "hedge"},
             "geometry": self._geo([(10.0, 61.0), (10.001, 61.0), (10.001, 61.001), (10.0, 61.0)])},
        ]
        fc = _build_feature_collection("trees", elements)
        by_id = {f["properties"]["osm_id"]: f for f in fc["features"]}
        assert by_id[1]["geometry"] == {"type": "Point", "coordinates": [10.4, 61.1]}
        assert by_id[1]["properties"]["type"] == "tree"
        assert by_id[1]["properties"]["genus"] == "Betula"
        assert by_id[2]["geometry"]["type"] == "LineString"
        assert len(by_id[2]["geometry"]["coordinates"]) == 3     # not closed
        assert by_id[2]["properties"]["type"] == "tree_row"
        assert by_id[3]["geometry"]["type"] == "LineString"     # a ring, still a line
        assert by_id[3]["properties"]["type"] == "hedge"


class TestWetlandSubtagIsKept:
    def test_way_and_relation(self):
        from services.osm_service import _build_feature_collection

        ring = [{"lon": 10.0, "lat": 61.0}, {"lon": 10.01, "lat": 61.0},
                {"lon": 10.01, "lat": 61.01}, {"lon": 10.0, "lat": 61.0}]
        elements = [
            {"type": "way", "id": 1, "tags": {"natural": "wetland", "wetland": "bog"},
             "geometry": ring},
            {"type": "way", "id": 2, "tags": {"natural": "wetland"}, "geometry": ring},
        ]
        fc = _build_feature_collection("water", elements)
        got = {f["properties"]["osm_id"]: f["properties"]["wetland"] for f in fc["features"]}
        assert got == {1: "bog", 2: ""}


BBOX = {"south": 59.22, "west": 14.88, "north": 59.26, "east": 14.96}


def _road_way(osm_id, highway, points, **tags):
    """A road way as Overpass returns it; `points` are (lon, lat)."""
    return {"type": "way", "id": osm_id, "tags": {"highway": highway, **tags},
            "geometry": [{"lon": lon, "lat": lat} for lon, lat in points]}


class TestHighwayRoadIsARoad:
    """`highway=road`: a road whose class the mapper did not know.

    E2E 2026-12-16, the Lanna map: both ways tagged so were bridges over the
    E18 (ways 200742848 and 118520376, the second on road 204). The road
    query left the value out, so each bridge was a gap between two road ends
    at the motorway bank and no deck was built.
    """

    # The road 204 bridge and the two ways it joins, as mapped.
    SOUTH = _road_way(1067652427, "secondary", [(14.9460, 59.2460), (14.9462, 59.2464)],
                      surface="asphalt", width="8.0")
    BRIDGE = _road_way(118520376, "road", [(14.9462, 59.2464), (14.9463, 59.2468), (14.9464, 59.2470)],
                       bridge="yes", layer="1", surface="asphalt", width="8.0", lanes="2")
    NORTH = _road_way(192280079, "secondary", [(14.9464, 59.2470), (14.9466, 59.2475)],
                      surface="asphalt", width="8.0")

    def test_the_road_query_asks_for_it(self):
        query = build_overpass_query(BBOX, ["roads"])
        selector = query[query.index('way["highway"~'):].split(";")[0]
        assert "|road)$" in selector

    def test_the_client_side_split_keeps_it(self):
        buckets = split_elements_by_category([self.SOUTH, self.BRIDGE, self.NORTH])
        assert [e["id"] for e in buckets["roads"]] == [1067652427, 118520376, 192280079]

    def test_the_bridge_becomes_a_feature_of_the_road_it_is_on(self):
        features = _process_road_elements([self.SOUTH, self.BRIDGE, self.NORTH])
        by_id = {f["properties"]["osm_id"]: f["properties"] for f in features}
        assert set(by_id) == {1067652427, 118520376, 192280079}     # it is there at all
        bridge = by_id[118520376]
        assert bridge["highway"] == "secondary"
        assert bridge["bridge"] == "yes"
        assert (bridge["surface"], bridge["width"], bridge["lanes"]) == ("asphalt", "8.0", "2")

    def test_no_feature_keeps_the_unknown_class(self):
        # No table downstream knows "road": prefabs, ranks, ditches, signs.
        from config.roads import OSM_ROAD_TAGS
        lone = _road_way(5, "road", [(14.90, 59.20), (14.91, 59.21)])
        features = _process_road_elements([self.SOUTH, self.BRIDGE, self.NORTH, lone])
        classes = [f["properties"]["highway"] for f in features]
        assert len(classes) == 4
        assert all(c in OSM_ROAD_TAGS for c in classes)

    def test_the_most_important_class_the_two_ends_share(self):
        # A track joins at one end and a service way at the other: neither is
        # at both ends, the secondary road is.
        ways = [("secondary", [1, 2]), ("road", [2, 3, 4]), ("secondary", [4, 5]),
                ("track", [2, 8]), ("service", [9, 4]), ("tertiary", [2, 10]), ("tertiary", [4, 11])]
        assert resolve_unknown_road_classes(ways)[1] == "secondary"

    def test_without_a_shared_class_it_is_unclassified(self):
        cases = {
            "nothing at either end": [("road", [1, 2])],
            "a road at one end only": [("primary", [0, 1]), ("road", [1, 2])],
            "different classes": [("primary", [0, 1]), ("road", [1, 2]), ("track", [2, 3])],
            # A road the piece only touches mid-way is another road, crossed.
            "touches mid-way": [("primary", [0, 1, 5]), ("road", [1, 2]), ("primary", [6, 2, 7])],
            "a closed loop": [("primary", [0, 1]), ("road", [1, 2, 3, 1])],
            "a chain of pieces": [("primary", [0, 1]), ("road", [1, 2]), ("road", [2, 3]), ("primary", [3, 4])],
        }
        for name, ways in cases.items():
            built = resolve_unknown_road_classes(ways)
            for (tagged, _), got in zip(ways, built):
                assert got == ("unclassified" if tagged == "road" else tagged), name

    def test_known_classes_are_never_touched(self):
        ways = [("track", [1, 2]), ("secondary", [2, 3]), ("track", [3, 4]), ("path", [])]
        assert resolve_unknown_road_classes(ways) == ["track", "secondary", "track", "path"]

    def test_the_sign_network_gets_the_same_ways_and_classes(self, monkeypatch):
        from services import osm_service

        assert "|road)$" in build_sign_query(BBOX)

        async def fake_query(query, **kwargs):
            def way(osm_id, highway, nodes):
                return {"type": "way", "id": osm_id, "nodes": nodes, "tags": {"highway": highway},
                        "geometry": [{"lat": 59.0 + n / 1000, "lon": 15.0} for n in nodes]}
            return {"elements": [way(1, "secondary", [1, 2]), way(2, "road", [2, 3]),
                                 way(3, "secondary", [3, 4]), way(4, "road", [7, 8])]}

        monkeypatch.setattr(osm_service, "_run_overpass_query", fake_query)
        data = asyncio.run(osm_service.fetch_road_sign_points(BBOX))
        assert {w["id"]: w["tags"]["highway"] for w in data["ways"]} == {
            1: "secondary", 2: "secondary", 3: "secondary", 4: "unclassified"}
