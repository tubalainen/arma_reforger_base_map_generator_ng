"""Åland (ISO code AX) uses the Finnish sources (#644).

Natural Earth lists Åland under its own code. The detector folds it into
Finland, so the area gets the Finnish DTM, orthophoto, CRS and every
per-country table without a second entry anywhere.
"""

import asyncio
import json

import pytest

from config import COUNTRY_CRS, ELEVATION_CONFIGS
from config.countries import COUNTRY_ALIASES
from services import country_detector as cd

MARIEHAMN = (19.94, 60.10)


def _box(west, south, east, north):
    return [[west, south], [east, south], [east, north], [west, north], [west, south]]


# About 1 km around Mariehamn.
MARIEHAMN_BOX = _box(19.93, 60.095, 19.948, 60.104)
# Åland and the south-west Finnish mainland (Turku), east of the Swedish coast.
ALAND_AND_MAINLAND = _box(19.6, 60.0, 22.6, 60.6)
# Åland and a strip of the Swedish coast (Väddö/Grisslehamn).
ALAND_AND_SWEDEN = _box(18.7, 60.0, 20.4, 60.4)


def _detect(polygon):
    return asyncio.run(cd.detect_countries(polygon))


def test_dataset_still_lists_aland_separately():
    """Presence first: without a raw AX feature the tests below prove nothing."""
    data = json.loads(cd._GEOJSON_FILE.read_text(encoding="utf-8"))
    raw = {(f["properties"].get("ISO_A2_EH") or f["properties"].get("ISO_A2"))
           for f in data["features"]}
    assert "AX" in raw
    assert "AX" in cd._RAW_CODES
    assert COUNTRY_ALIASES["AX"] == "FI"


def test_no_aliased_code_reaches_the_tables():
    assert "AX" not in cd._CODES
    assert "AX" not in cd._CODE_TO_GEOM


def test_mariehamn_point_is_finland():
    assert cd._get_country_for_point(*MARIEHAMN) == "FI"


def test_mariehamn_area_gets_the_finnish_sources():
    result = _detect(MARIEHAMN_BOX)
    assert result["countries"] == ["FI"]
    assert result["primary_country"] == "FI"
    assert result["crs"] == COUNTRY_CRS["FI"] == "EPSG:3067"
    # The code the pipeline carries selects the Finnish DTM.
    assert result["primary_country"] in ELEVATION_CONFIGS
    assert ELEVATION_CONFIGS[result["primary_country"]].coverage_id == "korkeusmalli_2m"
    assert cd._detect_countries_polygon(MARIEHAMN_BOX) == ["FI"]


def test_mariehamn_area_names_the_territory_for_the_ui():
    result = _detect(MARIEHAMN_BOX)
    assert result["territories"] == {"FI": {"code": "AX", "name": "Åland"}}


def test_mainland_finland_names_no_territory():
    result = _detect(_box(24.90, 60.16, 24.96, 60.19))  # Helsinki
    assert result["countries"] == ["FI"]
    assert result["territories"] == {}


def test_aland_and_mainland_is_one_country():
    result = _detect(ALAND_AND_MAINLAND)
    assert result["countries"] == ["FI"]
    assert result["primary_country"] == "FI"
    assert result["crs"] == "EPSG:3067"


def test_aland_outweighs_a_strip_of_sweden():
    """The overlap area of FI includes the Åland polygon."""
    result = _detect(ALAND_AND_SWEDEN)
    assert result["countries"] == ["FI", "SE"]
    assert result["primary_country"] == "FI"
    assert result["crs"] == "EPSG:3067"


def test_finland_geometry_includes_aland():
    from shapely.geometry import Point
    assert cd.country_geometry("FI").contains(Point(*MARIEHAMN))
    assert cd.country_geometry("AX") is None


def test_without_the_alias_aland_is_its_own_country(monkeypatch):
    """Guard: the alias is what makes the tests above pass."""
    monkeypatch.setattr(cd, "COUNTRY_ALIASES", {})
    codes, geoms, tree, raw = cd._load_country_geometries()
    assert "AX" in codes
    monkeypatch.setattr(cd, "_CODES", codes)
    monkeypatch.setattr(cd, "_GEOMS", geoms)
    monkeypatch.setattr(cd, "_TREE", tree)
    monkeypatch.setattr(cd, "_RAW_CODES", raw)
    assert cd._get_country_for_point(*MARIEHAMN) == "AX"
    result = _detect(MARIEHAMN_BOX)
    assert result["primary_country"] == "AX"
    assert result["crs"] != "EPSG:3067"
    assert result["primary_country"] not in ELEVATION_CONFIGS


# --- Place names: Swedish first on Åland, Finnish first on the mainland ------------

TURKU = (22.27, 60.45)
VILLAGE = 3010110


def _nls(pid, spelling, lang, lonlat):
    return {"type": "Feature",
            "geometry": {"type": "Point", "coordinates": list(lonlat)},
            "properties": {"placeId": pid, "placeType": VILLAGE, "spelling": spelling,
                           "language": lang, "scaleRelevance": 25000}}


def _names(features):
    from services.national_place_names import nls_places
    return sorted(p.name for p in nls_places(features))


def test_territory_at():
    assert cd.territory_at(*MARIEHAMN) == "AX"
    assert cd.territory_at(*TURKU) is None
    assert cd.territory_at(18.07, 59.33) is None      # Stockholm
    assert cd.territory_at(-25.0, 50.0) is None       # open ocean


def test_aland_place_takes_the_swedish_name():
    for order in (("fin", "swe"), ("swe", "fin")):    # either order from the service
        feats = [_nls(1, {"fin": "Maarianhamina", "swe": "Mariehamn"}[lang], lang, MARIEHAMN)
                 for lang in order]
        assert _names(feats) == ["Mariehamn"]


def test_aland_place_without_a_swedish_name_keeps_the_finnish_one():
    assert _names([_nls(1, "Ahvenanmaa", "fin", MARIEHAMN)]) == ["Ahvenanmaa"]


def test_mainland_place_stays_finnish_first():
    """Guard: the Swedish preference is by position, not for all of Finland."""
    for order in (("fin", "swe"), ("swe", "fin")):
        feats = [_nls(1, {"fin": "Turku", "swe": "Åbo"}[lang], lang, TURKU) for lang in order]
        assert _names(feats) == ["Turku"]


def test_one_map_over_aland_and_the_mainland_mixes_by_position():
    feats = [
        _nls(1, "Maarianhamina", "fin", MARIEHAMN), _nls(1, "Mariehamn", "swe", MARIEHAMN),
        _nls(2, "Turku", "fin", TURKU), _nls(2, "Åbo", "swe", TURKU),
    ]
    assert _names(feats) == ["Mariehamn", "Turku"]


def test_without_the_territory_order_aland_is_finnish_first(monkeypatch):
    """Guard: NLS_TERRITORY_LANGUAGES is what gives 'Mariehamn'."""
    from config import place_names as cfg
    monkeypatch.setattr(cfg, "NLS_TERRITORY_LANGUAGES", {})
    feats = [_nls(1, "Maarianhamina", "fin", MARIEHAMN), _nls(1, "Mariehamn", "swe", MARIEHAMN)]
    assert _names(feats) == ["Maarianhamina"]
