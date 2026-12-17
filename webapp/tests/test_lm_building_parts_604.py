"""#604: a Lantmäteriet building stored as several rows is one building.

Hidinge nya kyrka is LM id 11eb76af… in three rows, every attribute equal:
63, 645 and 33 m² pieces of one roof outline. The reader kept the first row
only, so the map got a 62 m² "public" house, the church body was dropped and
the OSM church (``building=yes`` + ``amenity=place_of_worship``) overlapped
nothing and could not lend its church tag.
"""

from __future__ import annotations

from pyproj import Transformer
from shapely import transform as shp_transform
from shapely.geometry import box, mapping, shape

from config import lm_buildings as cfg
from services import osm_service
from services.feature_extractor import extract_building_features
from services.lantmateriet import byggnader_service as bs

# Near Hidinge (EPSG:3006), so the WGS84 round trip is a real Swedish place.
X0, Y0 = 505000.0, 6565000.0
BBOX = (X0 - 500, Y0 - 500, X0 + 500, Y0 + 500)

_TO_WGS = Transformer.from_crs(3006, 4326, always_xy=True)


def _wgs(geom):
    import numpy as np

    def f(c):
        x, y = _TO_WGS.transform(c[:, 0], c[:, 1])
        return np.column_stack([x, y])
    return shp_transform(geom, f)


def _row(geom, oid="church-1", andamal=cfg.LM_SAMFUND, typ=2063, name=""):
    return {"geom": geom, "id": oid, "objekttypnr": typ, "andamal": andamal, "name": name}


# The church in three touching pieces, the small porch first as in the file.
PORCH = box(X0, Y0, X0 + 7, Y0 + 9)                    # 63 m²
NAVE = box(X0 + 7, Y0 - 6, X0 + 37, Y0 + 15.5)         # 645 m²
SACRISTY = box(X0 + 37, Y0, X0 + 43, Y0 + 5.5)         # 33 m²


def _features(rows):
    feats, _ = bs._to_wgs84_features(rows, BBOX)
    return feats


def test_rows_of_one_building_become_one_footprint():
    feats = _features([_row(PORCH), _row(NAVE), _row(SACRISTY)])
    assert len(feats) == 1
    props = feats[0]["properties"]
    assert props["osm_id"] == "church-1"
    assert shape(feats[0]["geometry"]).geom_type == "Polygon"
    whole = bs._whole_buildings([_row(PORCH), _row(NAVE), _row(SACRISTY)])
    assert len(whole) == 1
    assert abs(whole[0]["geom"].area - (63 + 645 + 33)) < 1.0


def test_osm_place_of_worship_over_the_parts_makes_a_church():
    """The whole chain on the Hidinge shape: LM rows, the OSM way as
    osm_service builds it, the merge and the extractor's prefab choice."""
    feats = _features([_row(PORCH), _row(NAVE), _row(SACRISTY)])
    tags = {"building": "yes", "amenity": "place_of_worship", "name": "Hidinge Nya Kyrka",
            "religion": "christian", "denomination": "lutheran"}
    osm = {"type": "Feature", "geometry": mapping(_wgs(NAVE.buffer(-0.5))),
           "properties": osm_service._building_properties(tags, 218422347, "way")}
    assert osm["properties"]["building_type"] == "church"
    fc, stats = bs.merge_with_osm({"features": feats}, {"features": [osm]}, None)
    assert stats["churches_from_osm"] == 1
    (lm,) = fc["features"]
    assert lm["properties"]["building_type"] == "church"
    assert lm["properties"]["name"] == "Hidinge Nya Kyrka"
    out = extract_building_features(fc, "SE", object_pack="sfp_objects")["buildings"]
    (b,) = out
    assert b["prefab_category"] == "Building_Church"
    assert "/Churches/" in b["enfusion_prefab"]


def test_same_outline_twice_counts_once():
    """One building read twice (two municipality files) stays one building."""
    feats = _features([_row(NAVE), _row(box(*NAVE.bounds))])
    assert [f["properties"]["osm_id"] for f in feats] == ["church-1"]
    whole = bs._whole_buildings([_row(NAVE), _row(box(*NAVE.bounds))])
    assert abs(whole[0]["geom"].area - NAVE.area) < 1e-6


def test_parts_that_do_not_touch_stay_parts():
    a = box(X0, Y0, X0 + 10, Y0 + 10)
    b = box(X0 + 50, Y0, X0 + 60, Y0 + 10)
    feats = _features([_row(a, oid="farm", andamal="Ekonomibyggnad;", typ=2065),
                       _row(b, oid="farm", andamal="Ekonomibyggnad;", typ=2065)])
    assert sorted(f["properties"]["osm_id"] for f in feats) == ["farm", "farm#2"]


def test_other_ids_keep_their_order_and_single_rows_are_untouched():
    house = box(X0 - 100, Y0, X0 - 90, Y0 + 10)
    rows = [_row(house, oid="h", andamal="Bostad;Småhus friliggande", typ=2061),
            _row(PORCH), _row(NAVE), _row(SACRISTY)]
    whole = bs._whole_buildings(rows)
    assert [r["id"] for r in whole] == ["h", "church-1"]
    assert whole[0] is rows[0]
