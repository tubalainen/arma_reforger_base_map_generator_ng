"""
Object packs: Workshop addons whose prefabs the generator may place (#309).

The rule for generated output is "depend on the base game only". An object
pack is the one decided exception: a named Workshop addon whose buildings
replace the base game's on maps of the countries it was made for. The first
and so far only pack is **SFP Objects**, Swedish houses and barns, the
default on Scandinavian maps (decision 2026-12-06).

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
    key: str                    # the value of the ``object_pack`` option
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

OBJECT_PACKS: dict[str, ObjectPack] = {SFP_OBJECTS.key: SFP_OBJECTS}

# Values of the ``object_pack`` generation option.
OBJECT_PACK_AUTO = "auto"       # the country's default pack, if it has one
OBJECT_PACK_NONE = "none"       # base game only, whatever the country


def resolve_object_pack(option: object, country_code: str | None) -> ObjectPack | None:
    """The pack a map is generated with.

    ``option`` is the request's ``object_pack``: missing or ``"auto"`` picks
    the default for ``country_code`` (the map's primary country), ``"none"``
    turns packs off, and a pack key forces that pack on any country. An
    unknown value is treated as ``"none"``: a typo must not add a Workshop
    dependency.
    """
    if option is None or option == "" or option == OBJECT_PACK_AUTO:
        code = (country_code or "").upper()
        for pack in OBJECT_PACKS.values():
            if code in pack.countries:
                return pack
        return None
    if isinstance(option, str):
        return OBJECT_PACKS.get(option.strip().lower())
    return None
