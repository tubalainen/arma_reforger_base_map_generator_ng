"""
Object packs: Workshop addons whose prefabs the generator may place (#309).

The rule for generated output is "depend on the base game only". An object
pack is the one decided exception: a named Workshop addon whose buildings
replace the base game's on maps of the countries it was made for. There are
two, both on by default on Scandinavian maps and each with its own switch:

* **Arma Scandinavian Objects** (#766), first in line: houses, flats,
  terraces, garages and sheds, a church, a school, farm and industrial
  buildings, a grocery, a station and a kiosk;
* **SFP Objects** (decision 2026-12-06), Swedish houses and barns, where the
  first has nothing of that kind and size, and the Swedish road signs
  (``config.road_signs``).

What a pack changes, and what it does not:

* It changes which building prefab a footprint gets
  (``config.buildings``: the pack's catalogue overlays the base one).
* The generated ``addon.gproj`` lists the pack's addon as a dependency
  **only when a pack prefab is actually written to a layer**. A map with a
  pack selected but no building that uses it still depends on the base game
  alone.
* Everything a pack prefab needs (GUID, class, RELATIVE_Y, box, box centre,
  foundation) is measured in Workbench exactly as for a base-game prefab,
  and pinned by ``tests/fixtures/object_pack_<key>.json``. Nothing comes
  from the addon's name, its Arma 3 namesake or memory.

A project that depends on an addon Workbench cannot find **does not open**:
the log says ``Addon '<map>' dependency '<GUID>' can't be added`` (measured
on Tools 1.9.0.42). The setup guide therefore names the addon before
anything else, and the off switch below exists.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ObjectPack:
    key: str                    # its value in the generation options
    name: str                   # the Workshop title
    addon_id: str               # ``ID`` in the addon's own addon.gproj
    addon_guid: str             # its ``GUID``: what a dependency list holds
    measured_version: str       # the addon version the catalogue was measured on
    countries: frozenset[str]   # ISO codes where it is the default


SFP_OBJECTS = ObjectPack(
    key="sfp_objects",
    name="SFP Objects",
    addon_id="SFPObjects",
    addon_guid="5D54C511D0AF8D9B",
    measured_version="0.0.17",
    # "Scandinavian maps": Sweden, Norway, Denmark. Finland is not in it;
    # that is a choice to make, not an oversight.
    countries=frozenset({"SE", "NO", "DK"}),
)

SCANDI_OBJECTS = ObjectPack(
    key="scandi_objects",
    name="Arma Scandinavian Objects",
    addon_id="SkandinaviskaObjekt",
    addon_guid="4011137F1A614505",
    measured_version="1.0.0",
    countries=frozenset({"SE", "NO", "DK"}),
)

# In order of choice: a map with several packs takes a building from the
# first that has one of its kind and size (``config.buildings
# .building_catalogue``), then the next, then the base game.
OBJECT_PACKS: dict[str, ObjectPack] = {
    SCANDI_OBJECTS.key: SCANDI_OBJECTS,
    SFP_OBJECTS.key: SFP_OBJECTS,
}

# Values of the ``object_pack`` and ``scandi_objects`` generation options.
OBJECT_PACK_AUTO = "auto"       # on in the pack's own countries
OBJECT_PACK_NONE = "none"       # off, whatever the country


def _is_auto(option: object) -> bool:
    return option is None or option == "" or option == OBJECT_PACK_AUTO


def resolve_object_packs(options: dict | None, country_code: str | None) -> tuple[ObjectPack, ...]:
    """The packs a map is generated with, first choice first (#766).

    Two options, one per switch on the page:

    * ``object_pack``, as before there were two packs: missing or ``"auto"``
      is SFP Objects where ``country_code`` (the map's primary country) is
      one of its countries, ``"none"`` is no SFP Objects, and a pack key
      forces that pack, and only that one, on any country.
    * ``scandi_objects``: ``"auto"`` is Arma Scandinavian Objects in its
      countries, ``"none"`` is without it, its key forces it on any country.
      **Missing**, it follows ``object_pack``: a request written before it
      existed still gets the base game alone for ``"none"`` and one pack
      alone for a key.

    An unknown value is treated as ``"none"``: a typo must not add a
    Workshop dependency.
    """
    options = options or {}
    code = (country_code or "").upper()
    first = options.get("object_pack")
    second = options.get("scandi_objects")
    chosen: set[str] = set()
    if _is_auto(first):
        if code in SFP_OBJECTS.countries:
            chosen.add(SFP_OBJECTS.key)
    elif isinstance(first, str):
        chosen.add(first.strip().lower())
    if second is None:
        second = OBJECT_PACK_AUTO if _is_auto(first) else OBJECT_PACK_NONE
    if _is_auto(second):
        if code in SCANDI_OBJECTS.countries:
            chosen.add(SCANDI_OBJECTS.key)
    elif isinstance(second, str) and second.strip().lower() == SCANDI_OBJECTS.key:
        chosen.add(SCANDI_OBJECTS.key)
    return tuple(pack for key, pack in OBJECT_PACKS.items() if key in chosen)
