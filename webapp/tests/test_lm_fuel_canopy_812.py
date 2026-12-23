"""#812: Lantmäteriet has no roofs on posts, so a petrol station's canopy is
OpenStreetMap's ``building=roof``, kept when Lantmäteriet's buildings replace
OSM's. Without Arma Scandinavian Objects nothing of it is seen."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from config.object_packs import SCANDI_OBJECTS, SFP_OBJECTS
from services import map_generator
from tests.test_scandi_landmarks_766 import LAT0, LON0, _feature, _fuel

BOX = {"west": LON0 - 0.01, "east": LON0 + 0.01, "south": LAT0 - 0.01, "north": LAT0 + 0.01}
PACKS = (SCANDI_OBJECTS, SFP_OBJECTS)


def _lm(*features):
    return {"type": "FeatureCollection", "features": list(features), "lm_unknown_purposes": {}}


def _merged(lm_houses, osm_houses):
    fc, _ = map_generator._sweden_buildings(
        _lm(*lm_houses), {"features": list(osm_houses)}, "OSM", None)
    return fc


def _street(monkeypatch, buildings, packs=PACKS):
    import services.osm_service as osm

    async def points(*args, **kwargs):
        return [_fuel((60.0, 60.0))]
    monkeypatch.setattr(osm, "fetch_street_objects", points)
    monkeypatch.setattr(map_generator, "_overpass_endpoints", lambda job: None)
    data = {"buildings": buildings}
    found = asyncio.run(map_generator.step_street_objects(data, BOX, packs))
    return data, found


def _shop():
    return _feature("commercial", 18, 10, bearing=90, north=20, osm_id=3)


def _roof(**kw):
    return _feature("roof", 16, 9, bearing=90, osm_id=2, **kw)


def test_the_canopy_comes_from_osm_and_the_shop_from_lantmateriet(monkeypatch):
    shop = _shop()
    data, found = _street(monkeypatch, _merged([shop], [_roof(), _feature("yes", 18, 10, bearing=90, north=20, osm_id=4)]))
    assert found["fuel_stations"] == {"stations": 1, "whole": 0, "canopies": 1, "shops": 1}
    kinds = sorted(f["properties"]["kind"] for f in data["landmarks"]["features"])
    assert kinds == ["fuel_canopy", "fuel_sign"]
    # The roof is no building of the map.
    (house,) = data["buildings"]["features"]
    assert house["properties"]["fuel_shop"] is True and "osm_roofs" not in data["buildings"]


@pytest.mark.parametrize("north, canopies", [(2.5, 0), (5.0, 0), (9.2, 1), (20.0, 1)])
def test_a_roof_with_a_house_on_it_is_left_out(monkeypatch, north, canopies):
    """The house 10 m deep: over most of it, over half of it, a sliver over its
    edge, clear of it."""
    _, found = _street(monkeypatch, _merged(
        [_feature("commercial", 18, 10, bearing=90, north=north, osm_id=3)], [_roof()]))
    assert found["fuel_stations"]["canopies"] == canopies


def test_a_kiosk_under_the_canopy_beside_a_larger_shop_is_seen(monkeypatch):
    kiosk = _feature("commercial", 3, 2, bearing=90, osm_id=5)
    fc = _merged([_shop(), kiosk], [_roof()])
    assert fc["osm_roofs"] == []


def test_without_the_addon_nothing_is_left_of_the_roofs(monkeypatch):
    data, found = _street(monkeypatch, _merged([_shop()], [_roof()]), packs=(SFP_OBJECTS,))
    assert found is None and "landmarks" not in data
    assert "osm_roofs" not in data["buildings"] and len(data["buildings"]["features"]) == 1


def test_a_canopy_lantmateriet_calls_a_building_is_the_canopy(monkeypatch):
    """#812, Eskilstuna: the two outlines are one thing. It is not made the
    shop, and the building is held back for the canopy."""
    from services.landmarks import hold_claimed_buildings

    house = _feature("commercial", 16.5, 9.5, bearing=90, osm_id="lm9")
    data, found = _street(monkeypatch, _merged([house, _shop()], [_roof()]))
    assert found["fuel_stations"] == {"stations": 1, "whole": 0, "canopies": 1, "shops": 1}
    shops = [b["properties"]["osm_id"] for b in data["buildings"]["features"] if b["properties"].get("fuel_shop")]
    assert shops == [3]
    placed = [{"id": b["properties"]["osm_id"], "geometry": b["geometry"]} for b in data["buildings"]["features"]]
    held, kept = hold_claimed_buildings(data["landmarks"]["features"], placed)
    assert [b["id"] for v in held.values() for b in v] == ["lm9"] and [b["id"] for b in kept] == [3]


def test_a_larger_house_over_the_roof_stays_a_house(monkeypatch):
    house = _feature("commercial", 30, 20, bearing=90, osm_id="lm9")
    assert _merged([house], [_roof()])["osm_roofs"] == []


def test_the_ground_of_a_building_that_is_the_canopy_is_levelled(monkeypatch):
    """Its house's own ground is not kept from the canopy; another house's is."""
    import services.building_pads as pads
    import services.heightmap_generator as hg
    from services.landmarks import footprint
    from services.prepared_ground import prepare_ground_step
    from tests.test_prepared_ground_766 import (
        CELL, N, PACKS as KEYS, _Local, _object, _road, _terrain, _under)

    monkeypatch.setattr(hg, "terrain_raster_bounds", lambda metadata, transformer: None)
    ring = [[191.0, 235.0], [209.0, 235.0], [209.0, 245.0], [191.0, 245.0], [191.0, 235.0]]

    def ground_masks(buildings, transformer, shape, cell):
        if not buildings:
            return None
        mask = np.zeros(shape, dtype=bool)
        mask[N - 1 - 125:N - 1 - 114, 92:108] = True
        return mask, mask
    monkeypatch.setattr(pads, "building_ground_masks", ground_masks)

    def fall(at):
        ground, road = _terrain()
        ground = ground - 0.02 * np.arange(N) * CELL
        canopy = _object("fuel_canopy", 200.0, 240.0, axis_deg=90.0, claimed_outline=ring)
        house = {"geometry": {"type": "Polygon", "coordinates": [[[x + at, z] for x, z in ring]]}}
        out, prepared = prepare_ground_step(
            ground, {"landmarks": {"features": [canopy]}, "object_packs": KEYS, "country": "SE"},
            [house], _Local(), {"warped_to_terrain": True}, CELL, None, {"features": [_road()]}, None, road)
        group = prepared.groups.get(("fuel_canopy", "node", 1))
        return None if group is None else np.ptp(_under(out, footprint(group[0])))

    assert fall(0.0) < 0.05
    assert fall(100.0) is None
