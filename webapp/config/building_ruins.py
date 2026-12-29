"""
Ruins only (issue #883): the ruin each building is written as.

"Ruins only" is a switch of the web app, off by default, for maps of a war
zone: every building of ``buildings.layer`` is written as a ruin. Nothing
about the ruins is invented. The game holds one for nearly every building we
place, the prefab that building turns into when it collapses:

* each building prefab names it, in the ``SCR_TimedPrefab.m_sRuinsPrefab`` of
  its ``SCR_DestructibleBuildingComponent`` (its own ``.et`` or one it
  inherits);
* the game spawns it **at the building's own transform**
  (``SCR_DestructibleBuildingComponent.c``, ``SCR_TimedPrefab.ExecuteEffect``:
  ``params.Transform = data.m_vStartMatrix``, ``ETransformMode.WORLD``; the
  ruin effect sets no ``m_bSnapToTerrain``).

So the pipeline stays what it is. A building is chosen by its footprint,
turned, moved off the roads and given its levelled ground as on any map, and
only the entity the layer writes changes: the ruin, at the building's origin
and yaw.

Provenance (game and Tools 1.9.0.42, Swedish Objects 1.0.10, SFP Objects
0.0.17), in two independent steps:

1. **Read from the prefab texts** (the game's ``addons/data/*.pak``, the
   packs' ``data.pak``): building -> ruin, the ruin's GUID, class and entity
   flags. ``tests/fixtures/building_ruins_gamedata.json``;
   ``tests.vanilla_resources.building_ruins_in_game`` reads it again from an
   installed game. The same reading of the entity ``Flags`` gives the
   measured ``BUILDING_PREFAB_RELATIVE_Y`` for all 72 base-game buildings.
2. **Measured in Workbench** (``workbench/sfp/probe.py``, nothing saved):
   each of the 67 ruins created once at layer Y 10 on a terrain at 50.6 m.
   All came back as ``StaticModelEntity`` at Y 10 with ``RELATIVE_Y`` clear,
   beside two control buildings at terrain + 10 and the factory hall at 10.
   ``tests/fixtures/building_ruins_measured.jsonl``.

What follows from the measurement:

* **A ruin's layer Y is an altitude**, where a building's is a height above
  the terrain (``config.buildings.building_layer_y``). It is the ground
  under the ruin's origin plus what its building stands above the ground
  (``building_floor_lift_m``, 0.3 m at most: the cowsheds'), so the ruin is
  exactly where the building would have been.
* **No ruin is set into the ground.** The one building that is
  (``BUILDING_PREFAB_SINK_M``: the SFP villa, 1.25 m, for its door) has no
  ruin of its own, and rubble is low: the base-game villa's ruin is 1.3 m
  high. A building with a ruin of its own may not be sunk (checked at
  import): its ruin would go down with it.
* **A ruin's box lies where its building's does**: on the same centre and a
  little inside it, 1.9 m past it at most (the shed's planks). One does not:
  the SFP pack's House04 names the ruin of another model,
  ``House_Village_E_1I03``, 25 m long for a house of 12.5 m. That one is
  overruled below.

Buildings without a ruin of their own (10 of the 112 catalogued), and
House04, get the ruin of another model, a **stand-in**:
``BUILDING_RUIN_STAND_IN``. Which model is a choice, not a measurement: a
ruin of the same kind (a dwelling for a dwelling, a shed for a shed) whose
box is nearest, from the base game or the building's own pack so that no new
dependency appears. A dwelling has two to draw from, so that a street of one
house model is not a street of one ruin (``building_ruin(path, pick)``). A
stand-in is placed box centre on box centre, long axis along long axis. The concrete bunker is left standing: the game gives it no
ruin and no ruin of another model is a bunker's.

The addon a ruin belongs to is a dependency only when that ruin is written,
as for a building (``config.object_packs``). A pack's house whose ruin is
the base game's asks for no addon.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.buildings import (
    BUILDING_PREFAB_ADDON,
    BUILDING_PREFAB_CENTRE_M,
    BUILDING_PREFAB_FOOTPRINT_M,
    BUILDING_PREFAB_GUIDS,
    building_floor_lift_m,
    building_sink_m,
    local_to_world,
    written_yaw_deg,
)

# ---------------------------------------------------------------------------
# The ruins: path -> the .et file's own resource GUID
# ---------------------------------------------------------------------------
# As each building's m_sRuinsPrefab references it; equal to the game's (or
# the pack's) resourceDatabase.rdb, and held to the rdb snapshot by
# tests/test_vanilla_resources.py.
BUILDING_RUIN_GUIDS: dict[str, str] = {
    # The base game
    "Prefabs/Structures/Agriculture/Barn/Barn_E_03/Dst/"
    "Barn_E_03_Ruin.et": "B3042E0FAB266A4B",
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/Dst/"
    "CowShed_E_01_ruin_long.et": "658A1D4743B7D555",
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/Dst/"
    "CowShed_E_01_ruin_short.et": "0EECC1F3DBA9CBD2",
    "Prefabs/Structures/Agriculture/Hayloft/Hayloft_E_01/Dst/"
    "Hayloft_E_01_wood_Ruin.et": "2C6D4BD051219A71",
    "Prefabs/Structures/Airport/ControlTower_01/Dst/"
    "ControlTower_01_Ruin.et": "4D2600AFD91B0F39",
    "Prefabs/Structures/Airport/Hangar_01/Dst/"
    "Hangar_01_Ruin.et": "F4E24B84685A2F15",
    "Prefabs/Structures/Commercial/Booth/NewspaperBooth_E_01/"
    "BoothNews_E_01_ruin.et": "9790E8BDE3B6C430",
    "Prefabs/Structures/Commercial/Booth/NewspaperBooth_E_01/"
    "BoothNews_E_01_ruin_grey.et": "BB84552B70777F87",
    "Prefabs/Structures/Commercial/Booth/NewspaperBooth_E_01/"
    "BoothNews_E_01_ruin_redwhite.et": "CCDC86B4709DD13F",
    "Prefabs/Structures/Commercial/Pubs/PubVillage_E_1L01/"
    "PubVillage_E_1L01_Ruin.et": "E5D8C019DF9A31A2",
    "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/Dst/"
    "PubVillage_E_2L01_Ruin.et": "C9D82387C8E5510E",
    "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/Dst/Ruins/"
    "ShopHouse_E_2I01t_Ruin.et": "267989BFDBA860CA",
    "Prefabs/Structures/Commercial/Shops/ShopModern_E_01/Dst/"
    "ShopModern_E_01_Ruin.et": "3F74605EA9D458C2",
    "Prefabs/Structures/Cultural/Chapels/Chapel_01/Dst/"
    "Chapel_01_Ruin.et": "2AD59DA15EFBA7D3",
    "Prefabs/Structures/Cultural/Churches/ChurchSmall_E_01/Dst/"
    "ChurchSmall_E_01_Ruin.et": "15C3FA7DE0985361",
    "Prefabs/Structures/Cultural/Churches/Church_01/Dst/"
    "Church_01_ruin.et": "526CAAF8900F4692",
    "Prefabs/Structures/Houses/Farm/FarmHouse_E_1L01/Dst/"
    "FarmHouse_E_1L01_Ruin.et": "AE32E09A3E9BD8E5",
    "Prefabs/Structures/Houses/Shed/Shed_01/Dst/"
    "Shed_01_Ruin.et": "BE34698CFA200F28",
    "Prefabs/Structures/Houses/Shed/Shed_03/Dst/"
    "Shed_03_Ruin.et": "C1D03F7CBD90D33E",
    "Prefabs/Structures/Houses/Town/House_Town_E_2I01/Dst/"
    "House_Town_E_2I01_Ruin.et": "5BB8BEE485D9CFF5",
    "Prefabs/Structures/Houses/Villa/Villa_E_2I01/Dst/"
    "Villa_E_2I01_Ruin.et": "5AB1675A279FB6F4",
    "Prefabs/Structures/Houses/Village/HouseAddon_Garage_E_01/Dst/"
    "HouseAddon_Garage_E_01_Ruin.et": "D184E9B1FB43DDFB",
    "Prefabs/Structures/Houses/Village/House_Village_E_1I01/Dst/"
    "House_Village_E_1I01_ruin.et": "4F6DFCD4A15BEAFD",
    "Prefabs/Structures/Houses/Village/House_Village_E_1I03/Dst/"
    "House_Village_E_1I03_Ruin.et": "D9EAAFD792F340DD",
    "Prefabs/Structures/Houses/Wooden/House_Wooden_E_1I01/Dst/"
    "House_Wooden_E_1I01_Ruin.et": "5CB8A53DA9559013",
    "Prefabs/Structures/Industrial/Houses/FactoryHall_E_01/Dst/"
    "FactoryHall_E_01_Ruin.et": "735A5F89B907F214",
    "Prefabs/Structures/Industrial/Houses/Office_E_01/Dst/"
    "Office_E_01_Ruin.et": "39E1D4814E11730C",
    "Prefabs/Structures/Industrial/Houses/Warehouse_01/Dst/"
    "Warehouse_01_Ruin.et": "7F96B9CA8347BD28",
    "Prefabs/Structures/Infrastructure/Power/TransformerSubstation_01/Dst/"
    "TransformerSubstation_01_Ruin.et": "735496DA6313B528",
    "Prefabs/Structures/Military/Bunkers/ShelterMilitary_E_01/"
    "ShelterMilitary_E_01_Ruin.et": "027A182FB4459430",
    "Prefabs/Structures/Military/Bunkers/ShelterMilitary_E_01/"
    "ShelterMilitary_E_01_long_Ruin.et": "39DF21654D4BACDE",
    "Prefabs/Structures/Military/Houses/Barracks_01/"
    "Barracks_01_Ruin.et": "72B7F3D93EE8863C",
    "Prefabs/Structures/Military/Houses/Barracks_E_02/Dst/"
    "Barracks_E_02_Ruin.et": "FB10F7B4A3758303",
    "Prefabs/Structures/Military/Houses/Cafeteria_E_01/Dst/"
    "Cafeteria_E_01_Ruin.et": "EE6FAE703FF35ED2",
    "Prefabs/Structures/Military/Houses/ClubMilitary_01/Dst/"
    "ClubMilitary_01_Ruin.et": "C4EB729F1DF5EB3F",
    "Prefabs/Structures/Military/Houses/GarageMilitary_E_01/"
    "GarageMilitary_E_01_Ruin.et": "2294CE3A915EE335",
    "Prefabs/Structures/Military/Houses/GuardHouse_01/"
    "GuardHouse_01_Ruin.et": "E3C07F15B8DCA63B",
    "Prefabs/Structures/Military/Houses/GuardHouse_02/"
    "GuardHouse_02_Ruin.et": "48DA20662860804D",
    "Prefabs/Structures/Military/Houses/ShedMilitary_01/Dst/"
    "ShedMilitary_E_01_Ruin.et": "2DBAD11AD8B5589D",
    "Prefabs/Structures/Recreation/Gym_02/Dst/"
    "Gym_E_02_ruin.et": "9B25960A8C0281C3",
    "Prefabs/Structures/Services/Fire/FireStation_E_01/"
    "FireStation_E_01_Ruin.et": "35E0B98A93BF8EEA",
    "Prefabs/Structures/Services/Government/MunicipalOffice_E_01/Dst/"
    "MunicipalOffice_E_01_Ruin.et": "9200E0218B1F3E0F",
    "Prefabs/Structures/Services/Hotels/MountainHotel_01/Dst/"
    "MountainHotel_01_Ruin.et": "8CC79D53627C3947",
    # Swedish Objects (config.object_packs.SCANDI_OBJECTS)
    "Prefabs/Structures/Agriculture/Nordic/Ladugard/Dst/"
    "SO_Ladugard_01_Ruin.et": "6D468FF5E83037A0",
    "Prefabs/Structures/Commercial/Nordic/Dst/"
    "SO_Bensinstation_Butik_Ruin.et": "B21A8994E83D287C",
    "Prefabs/Structures/Commercial/Nordic/Dst/"
    "SO_Korvkiosk_01_Ruin.et": "06500D95ABBDDDCE",
    "Prefabs/Structures/Commercial/Nordic/Dst/"
    "SO_Lanthandel_01_Ruin.et": "7F66B072F757FCF1",
    "Prefabs/Structures/Cultural/Nordic/Dst/"
    "SO_Kyrka_Landsort_Ruin.et": "DDB884CFCE667286",
    "Prefabs/Structures/Houses/Nordic/Dass/Dst/"
    "SO_Dass_01_Ruin.et": "C569E01F61D84A9B",
    "Prefabs/Structures/Houses/Nordic/Dst/"
    "SO_House_Wooden_E_1I01_Ruin_Falu.et": "6FD0CF51BA0E2CCE",
    "Prefabs/Structures/Houses/Nordic/Dst/"
    "SO_Lamellhus_3van_Ruin.et": "3C4B55EA636F8450",
    "Prefabs/Structures/Houses/Nordic/Dst/"
    "SO_Skola_Tegel_Ruin.et": "0F38631E34BD2574",
    "Prefabs/Structures/Houses/Nordic/Radhus/Dst/"
    "SO_Radhus_4_Ruin.et": "348C2D1DD295806B",
    "Prefabs/Structures/Houses/Nordic/Smahus/Dst/"
    "SO_Forrad_Liten_Falu_Ruin.et": "BDC3FE5D44794216",
    "Prefabs/Structures/Houses/Nordic/Smahus/Dst/"
    "SO_Garage_Gul_Ruin.et": "EFC38B51973D1F2F",
    "Prefabs/Structures/Houses/Nordic/Smahus/Dst/"
    "SO_Garage_Vit_Ruin.et": "F9A47769ECFABFEA",
    "Prefabs/Structures/Houses/Nordic/Villa60/Dst/"
    "SO_Villa60_PanelBrun_Ruin.et": "F8EC8D6961C1C841",
    "Prefabs/Structures/Houses/Nordic/Villa60/Dst/"
    "SO_Villa60_PanelGul_Ruin.et": "7518F474163E4D2A",
    "Prefabs/Structures/Houses/Nordic/Villa60/Dst/"
    "SO_Villa60_TegelRod_Ruin.et": "F80703BE9480782C",
    "Prefabs/Structures/Industrial/Nordic/Fabrik/Dst/"
    "SO_Fabrik_Ruin.et": "75748C5E956FC600",
    "Prefabs/Structures/Industrial/Nordic/Maskinhall/Dst/"
    "SO_Maskinhall_Falu_Ruin.et": "7378B74C627D61CB",
    "Prefabs/Structures/Industrial/Nordic/Maskinhall/Dst/"
    "SO_Maskinhall_Ljusgra_Ruin.et": "1EFB844ECE4C53BA",
    "Prefabs/Structures/Infrastructure/Nordic/Sjobod/Dst/"
    "SO_Sjobod_01_Gra_Ruin.et": "656D4438F2FFAB34",
    "Prefabs/Structures/Infrastructure/Nordic/Sjobod/Dst/"
    "SO_Sjobod_01_Gul_Ruin.et": "6BD3AB02BF946ED7",
    "Prefabs/Structures/Infrastructure/Nordic/Sjobod/Dst/"
    "SO_Sjobod_01_Ruin.et": "05D270C885E35F45",
    "Prefabs/Structures/Infrastructure/Nordic/Sjobod/Dst/"
    "SO_Sjobod_01_Vit_Ruin.et": "AEDF48021913B282",
    "Prefabs/Structures/Infrastructure/Nordic/Station/Dst/"
    "SO_Station_01_Ruin.et": "947A20BD720C1690",
}

# The Workshop addon a ruin belongs to (a ``config.object_packs`` key); a
# ruin not named here is the base game's. SFP Objects has no ruin of its
# own: its buildings name the base game's.
BUILDING_RUIN_ADDON: dict[str, str] = {
    path: "scandi_objects" for path in BUILDING_RUIN_GUIDS
    if "/Nordic/" in path
}

# Class and Y, per ruin and measured (see the module docstring). Explicit per
# path as in config.buildings: the class is read off a reference, never
# assumed, and a ruin that carried RELATIVE_Y would need Y 0, not an
# altitude.
BUILDING_RUIN_CLASS: dict[str, str] = {
    path: "StaticModelEntity" for path in BUILDING_RUIN_GUIDS
}
BUILDING_RUIN_RELATIVE_Y: dict[str, bool] = {
    path: False for path in BUILDING_RUIN_GUIDS
}

# ---------------------------------------------------------------------------
# A ruin's own box: ((width X, depth Z), (centre X, centre Z)) in metres
# ---------------------------------------------------------------------------
# ``IEntity.GetBounds`` of the root entity at yaw 0, from the same probe run.
# Used to place a stand-in and to check that a ruin lies where its building
# does. The debris piles some ruins carry as children are not in it (the
# villa's reach 11 m from its origin, as the villa's own steps do).
BUILDING_RUIN_BOX_M: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "Prefabs/Structures/Agriculture/Barn/Barn_E_03/Dst/"
    "Barn_E_03_Ruin.et": ((16.55, 6.46), (-0.32, -0.01)),
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/Dst/"
    "CowShed_E_01_ruin_long.et": ((18.16, 70.1), (0.56, -9.94)),
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/Dst/"
    "CowShed_E_01_ruin_short.et": ((18.15, 46.2), (0.57, 2.01)),
    "Prefabs/Structures/Agriculture/Hayloft/Hayloft_E_01/Dst/"
    "Hayloft_E_01_wood_Ruin.et": ((24.21, 17.33), (-0.24, -0.02)),
    "Prefabs/Structures/Airport/ControlTower_01/Dst/"
    "ControlTower_01_Ruin.et": ((17.35, 15.27), (0.13, 3.21)),
    "Prefabs/Structures/Airport/Hangar_01/Dst/"
    "Hangar_01_Ruin.et": ((44.18, 37.93), (-0.02, 3.93)),
    "Prefabs/Structures/Commercial/Booth/NewspaperBooth_E_01/"
    "BoothNews_E_01_ruin.et": ((2.6, 4.47), (0.24, -0.16)),
    "Prefabs/Structures/Commercial/Booth/NewspaperBooth_E_01/"
    "BoothNews_E_01_ruin_grey.et": ((2.6, 4.47), (0.24, -0.16)),
    "Prefabs/Structures/Commercial/Booth/NewspaperBooth_E_01/"
    "BoothNews_E_01_ruin_redwhite.et": ((2.6, 4.47), (0.24, -0.16)),
    "Prefabs/Structures/Commercial/Pubs/PubVillage_E_1L01/"
    "PubVillage_E_1L01_Ruin.et": ((15.66, 13.17), (0.37, -0.32)),
    "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/Dst/"
    "PubVillage_E_2L01_Ruin.et": ((17.12, 16.1), (-0.53, -1.1)),
    "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/Dst/Ruins/"
    "ShopHouse_E_2I01t_Ruin.et": ((12.36, 16.49), (0.04, -0.46)),
    "Prefabs/Structures/Commercial/Shops/ShopModern_E_01/Dst/"
    "ShopModern_E_01_Ruin.et": ((24.21, 19.7), (0.67, -3.6)),
    "Prefabs/Structures/Cultural/Chapels/Chapel_01/Dst/"
    "Chapel_01_Ruin.et": ((4.31, 4.23), (0.01, -0.09)),
    "Prefabs/Structures/Cultural/Churches/ChurchSmall_E_01/Dst/"
    "ChurchSmall_E_01_Ruin.et": ((15.45, 21.6), (0.0, -1.65)),
    "Prefabs/Structures/Cultural/Churches/Church_01/Dst/"
    "Church_01_ruin.et": ((18.87, 32.81), (2.06, 2.09)),
    "Prefabs/Structures/Houses/Farm/FarmHouse_E_1L01/Dst/"
    "FarmHouse_E_1L01_Ruin.et": ((15.1, 20.11), (-2.2, 1.13)),
    "Prefabs/Structures/Houses/Shed/Shed_01/Dst/"
    "Shed_01_Ruin.et": ((6.49, 6.13), (-0.17, -0.28)),
    "Prefabs/Structures/Houses/Shed/Shed_03/Dst/"
    "Shed_03_Ruin.et": ((3.44, 3.77), (0.12, 0.32)),
    "Prefabs/Structures/Houses/Town/House_Town_E_2I01/Dst/"
    "House_Town_E_2I01_Ruin.et": ((12.36, 16.4), (0.04, -0.5)),
    "Prefabs/Structures/Houses/Villa/Villa_E_2I01/Dst/"
    "Villa_E_2I01_Ruin.et": ((13.61, 11.13), (-0.48, 1.38)),
    "Prefabs/Structures/Houses/Village/HouseAddon_Garage_E_01/Dst/"
    "HouseAddon_Garage_E_01_Ruin.et": ((6.6, 8.01), (-0.11, -0.54)),
    "Prefabs/Structures/Houses/Village/House_Village_E_1I01/Dst/"
    "House_Village_E_1I01_ruin.et": ((8.38, 12.12), (-0.14, 0.15)),
    "Prefabs/Structures/Houses/Village/House_Village_E_1I03/Dst/"
    "House_Village_E_1I03_Ruin.et": ((14.68, 25.06), (-1.72, 0.07)),
    "Prefabs/Structures/Houses/Wooden/House_Wooden_E_1I01/Dst/"
    "House_Wooden_E_1I01_Ruin.et": ((12.83, 6.63), (0.86, -0.02)),
    "Prefabs/Structures/Industrial/Houses/FactoryHall_E_01/Dst/"
    "FactoryHall_E_01_Ruin.et": ((37.0, 24.26), (-0.4, 5.03)),
    "Prefabs/Structures/Industrial/Houses/Office_E_01/Dst/"
    "Office_E_01_Ruin.et": ((17.03, 14.28), (-0.33, -0.51)),
    "Prefabs/Structures/Industrial/Houses/Warehouse_01/Dst/"
    "Warehouse_01_Ruin.et": ((37.23, 14.23), (-1.75, -0.09)),
    "Prefabs/Structures/Infrastructure/Power/TransformerSubstation_01/Dst/"
    "TransformerSubstation_01_Ruin.et": ((3.59, 3.61), (-0.01, 0.0)),
    "Prefabs/Structures/Military/Bunkers/ShelterMilitary_E_01/"
    "ShelterMilitary_E_01_Ruin.et": ((10.54, 7.1), (0.25, -1.1)),
    "Prefabs/Structures/Military/Bunkers/ShelterMilitary_E_01/"
    "ShelterMilitary_E_01_long_Ruin.et": ((10.54, 10.28), (0.25, -0.32)),
    "Prefabs/Structures/Military/Houses/Barracks_01/"
    "Barracks_01_Ruin.et": ((15.09, 30.05), (0.0, -1.22)),
    "Prefabs/Structures/Military/Houses/Barracks_E_02/Dst/"
    "Barracks_E_02_Ruin.et": ((45.5, 14.48), (-0.01, -0.0)),
    "Prefabs/Structures/Military/Houses/Cafeteria_E_01/Dst/"
    "Cafeteria_E_01_Ruin.et": ((44.73, 17.32), (0.7, 0.58)),
    "Prefabs/Structures/Military/Houses/ClubMilitary_01/Dst/"
    "ClubMilitary_01_Ruin.et": ((15.09, 19.28), (-0.0, 1.46)),
    "Prefabs/Structures/Military/Houses/GarageMilitary_E_01/"
    "GarageMilitary_E_01_Ruin.et": ((49.24, 25.24), (4.32, 3.89)),
    "Prefabs/Structures/Military/Houses/GuardHouse_01/"
    "GuardHouse_01_Ruin.et": ((7.55, 8.48), (0.02, 0.85)),
    "Prefabs/Structures/Military/Houses/GuardHouse_02/"
    "GuardHouse_02_Ruin.et": ((12.5, 13.67), (-0.3, 0.41)),
    "Prefabs/Structures/Military/Houses/ShedMilitary_01/Dst/"
    "ShedMilitary_E_01_Ruin.et": ((4.63, 3.65), (-0.02, -0.02)),
    "Prefabs/Structures/Recreation/Gym_02/Dst/"
    "Gym_E_02_ruin.et": ((18.96, 38.46), (-2.3, 0.44)),
    "Prefabs/Structures/Services/Fire/FireStation_E_01/"
    "FireStation_E_01_Ruin.et": ((15.46, 15.21), (-0.19, 0.0)),
    "Prefabs/Structures/Services/Government/MunicipalOffice_E_01/Dst/"
    "MunicipalOffice_E_01_Ruin.et": ((23.64, 17.56), (0.51, 0.66)),
    "Prefabs/Structures/Services/Hotels/MountainHotel_01/Dst/"
    "MountainHotel_01_Ruin.et": ((32.18, 17.63), (-3.01, -5.09)),
    "Prefabs/Structures/Agriculture/Nordic/Ladugard/Dst/"
    "SO_Ladugard_01_Ruin.et": ((27.55, 14.5), (0.78, 0.0)),
    "Prefabs/Structures/Commercial/Nordic/Dst/"
    "SO_Bensinstation_Butik_Ruin.et": ((16.38, 15.59), (0.29, -0.0)),
    "Prefabs/Structures/Commercial/Nordic/Dst/"
    "SO_Korvkiosk_01_Ruin.et": ((6.15, 4.32), (-0.47, 0.74)),
    "Prefabs/Structures/Commercial/Nordic/Dst/"
    "SO_Lanthandel_01_Ruin.et": ((23.68, 19.4), (-0.1, 0.9)),
    "Prefabs/Structures/Cultural/Nordic/Dst/"
    "SO_Kyrka_Landsort_Ruin.et": ((15.45, 21.6), (0.0, -1.65)),
    "Prefabs/Structures/Houses/Nordic/Dass/Dst/"
    "SO_Dass_01_Ruin.et": ((4.0, 2.74), (-0.05, 0.18)),
    "Prefabs/Structures/Houses/Nordic/Dst/"
    "SO_House_Wooden_E_1I01_Ruin_Falu.et": ((12.83, 6.63), (0.86, -0.02)),
    "Prefabs/Structures/Houses/Nordic/Dst/"
    "SO_Lamellhus_3van_Ruin.et": ((24.0, 13.5), (0.0, -0.35)),
    "Prefabs/Structures/Houses/Nordic/Dst/"
    "SO_Skola_Tegel_Ruin.et": ((53.08, 17.26), (0.03, 1.31)),
    "Prefabs/Structures/Houses/Nordic/Radhus/Dst/"
    "SO_Radhus_4_Ruin.et": ((26.7, 17.15), (0.0, -0.62)),
    "Prefabs/Structures/Houses/Nordic/Smahus/Dst/"
    "SO_Forrad_Liten_Falu_Ruin.et": ((6.49, 6.13), (-0.17, -0.28)),
    "Prefabs/Structures/Houses/Nordic/Smahus/Dst/"
    "SO_Garage_Gul_Ruin.et": ((4.96, 9.73), (-0.0, 0.63)),
    "Prefabs/Structures/Houses/Nordic/Smahus/Dst/"
    "SO_Garage_Vit_Ruin.et": ((4.96, 9.73), (-0.0, 0.63)),
    "Prefabs/Structures/Houses/Nordic/Villa60/Dst/"
    "SO_Villa60_PanelBrun_Ruin.et": ((21.05, 10.11), (-0.05, -0.16)),
    "Prefabs/Structures/Houses/Nordic/Villa60/Dst/"
    "SO_Villa60_PanelGul_Ruin.et": ((21.05, 10.11), (-0.05, -0.16)),
    "Prefabs/Structures/Houses/Nordic/Villa60/Dst/"
    "SO_Villa60_TegelRod_Ruin.et": ((21.05, 10.11), (-0.05, -0.16)),
    "Prefabs/Structures/Industrial/Nordic/Fabrik/Dst/"
    "SO_Fabrik_Ruin.et": ((37.0, 24.26), (-0.4, 5.03)),
    "Prefabs/Structures/Industrial/Nordic/Maskinhall/Dst/"
    "SO_Maskinhall_Falu_Ruin.et": ((37.23, 14.23), (-1.75, -0.09)),
    "Prefabs/Structures/Industrial/Nordic/Maskinhall/Dst/"
    "SO_Maskinhall_Ljusgra_Ruin.et": ((37.23, 14.23), (-1.75, -0.09)),
    "Prefabs/Structures/Infrastructure/Nordic/Sjobod/Dst/"
    "SO_Sjobod_01_Gra_Ruin.et": ((5.32, 10.2), (0.0, 0.8)),
    "Prefabs/Structures/Infrastructure/Nordic/Sjobod/Dst/"
    "SO_Sjobod_01_Gul_Ruin.et": ((5.32, 10.2), (0.0, 0.8)),
    "Prefabs/Structures/Infrastructure/Nordic/Sjobod/Dst/"
    "SO_Sjobod_01_Ruin.et": ((5.32, 10.2), (0.0, 0.8)),
    "Prefabs/Structures/Infrastructure/Nordic/Sjobod/Dst/"
    "SO_Sjobod_01_Vit_Ruin.et": ((5.32, 10.2), (0.0, 0.8)),
    "Prefabs/Structures/Infrastructure/Nordic/Station/Dst/"
    "SO_Station_01_Ruin.et": ((40.0, 16.58), (0.0, -1.21)),
}


# ---------------------------------------------------------------------------
# Building -> the ruin the game leaves of it
# ---------------------------------------------------------------------------
# Every catalogued building whose prefab chain names a ruin: 71 of the base
# game's 72, 27 of Swedish Objects' 30, 4 of SFP Objects' 10.
BUILDING_OWN_RUIN: dict[str, str] = {
    "Prefabs/Structures/Agriculture/Barn/Barn_E_03/"
    "Barn_E_03_closed.et":
        "Prefabs/Structures/Agriculture/Barn/Barn_E_03/Dst/"
        "Barn_E_03_Ruin.et",
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/"
    "CowShed_E_01_long.et":
        "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/Dst/"
        "CowShed_E_01_ruin_long.et",
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/"
    "CowShed_E_01_short.et":
        "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/Dst/"
        "CowShed_E_01_ruin_short.et",
    "Prefabs/Structures/Agriculture/Hayloft/Hayloft_E_01/"
    "Hayloft_E_01_wood_red.et":
        "Prefabs/Structures/Agriculture/Hayloft/Hayloft_E_01/Dst/"
        "Hayloft_E_01_wood_Ruin.et",
    "Prefabs/Structures/Agriculture/Nordic/Ladugard/"
    "SO_Ladugard_01.et":
        "Prefabs/Structures/Agriculture/Nordic/Ladugard/Dst/"
        "SO_Ladugard_01_Ruin.et",
    "Prefabs/Structures/Airport/ControlTower_01/"
    "ControlTower_01.et":
        "Prefabs/Structures/Airport/ControlTower_01/Dst/"
        "ControlTower_01_Ruin.et",
    "Prefabs/Structures/Airport/Hangar_01/"
    "Hangar_01.et":
        "Prefabs/Structures/Airport/Hangar_01/Dst/"
        "Hangar_01_Ruin.et",
    "Prefabs/Structures/Commercial/Booth/NewspaperBooth_E_01/"
    "NewspaperBooth_E_01_grey.et":
        "Prefabs/Structures/Commercial/Booth/NewspaperBooth_E_01/"
        "BoothNews_E_01_ruin_grey.et",
    "Prefabs/Structures/Commercial/Booth/NewspaperBooth_E_01/"
    "NewspaperBooth_E_01_redwhite.et":
        "Prefabs/Structures/Commercial/Booth/NewspaperBooth_E_01/"
        "BoothNews_E_01_ruin_redwhite.et",
    "Prefabs/Structures/Commercial/Booth/NewspaperBooth_E_01/"
    "NewspaperBooth_E_01_redyellow.et":
        "Prefabs/Structures/Commercial/Booth/NewspaperBooth_E_01/"
        "BoothNews_E_01_ruin.et",
    "Prefabs/Structures/Commercial/Nordic/"
    "SO_Bensinstation_Butik.et":
        "Prefabs/Structures/Commercial/Nordic/Dst/"
        "SO_Bensinstation_Butik_Ruin.et",
    "Prefabs/Structures/Commercial/Nordic/"
    "SO_Korvkiosk_01.et":
        "Prefabs/Structures/Commercial/Nordic/Dst/"
        "SO_Korvkiosk_01_Ruin.et",
    "Prefabs/Structures/Commercial/Nordic/"
    "SO_Lanthandel_01.et":
        "Prefabs/Structures/Commercial/Nordic/Dst/"
        "SO_Lanthandel_01_Ruin.et",
    "Prefabs/Structures/Commercial/Pubs/PubVillage_E_1L01/"
    "PubVillage_E_1L01.et":
        "Prefabs/Structures/Commercial/Pubs/PubVillage_E_1L01/"
        "PubVillage_E_1L01_Ruin.et",
    "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/"
    "PubVillage_E_2L01_V1.et":
        "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/Dst/"
        "PubVillage_E_2L01_Ruin.et",
    "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/"
    "PubVillage_E_2L01_V2.et":
        "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/Dst/"
        "PubVillage_E_2L01_Ruin.et",
    "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/"
    "PubVillage_E_2L01_V3_UCeperu.et":
        "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/Dst/"
        "PubVillage_E_2L01_Ruin.et",
    "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/"
    "PubVillage_E_2L01_V4_UGrocha.et":
        "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/Dst/"
        "PubVillage_E_2L01_Ruin.et",
    "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/"
    "PubVillage_E_2L01_V5_Mortonka.et":
        "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/Dst/"
        "PubVillage_E_2L01_Ruin.et",
    "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/"
    "PubVillage_E_2L01_V6_Upirata.et":
        "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/Dst/"
        "PubVillage_E_2L01_Ruin.et",
    "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/"
    "PubVillage_E_2L01_V8_ProgresBar.et":
        "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/Dst/"
        "PubVillage_E_2L01_Ruin.et",
    "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/"
    "ShopHouse_E_2I01t_clothesstore.et":
        "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/Dst/Ruins/"
        "ShopHouse_E_2I01t_Ruin.et",
    "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/"
    "ShopHouse_E_2I01t_drugstore.et":
        "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/Dst/Ruins/"
        "ShopHouse_E_2I01t_Ruin.et",
    "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/"
    "ShopHouse_E_2I01t_foodstore.et":
        "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/Dst/Ruins/"
        "ShopHouse_E_2I01t_Ruin.et",
    "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/"
    "ShopHouse_E_2I01t_householdwares.et":
        "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/Dst/Ruins/"
        "ShopHouse_E_2I01t_Ruin.et",
    "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/"
    "ShopHouse_E_2I01t_shoestore.et":
        "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/Dst/Ruins/"
        "ShopHouse_E_2I01t_Ruin.et",
    "Prefabs/Structures/Commercial/Shops/ShopModern_E_01/"
    "ShopModern_E_01.et":
        "Prefabs/Structures/Commercial/Shops/ShopModern_E_01/Dst/"
        "ShopModern_E_01_Ruin.et",
    "Prefabs/Structures/Cultural/Chapels/Chapel_01/"
    "Chapel_01_pink.et":
        "Prefabs/Structures/Cultural/Chapels/Chapel_01/Dst/"
        "Chapel_01_Ruin.et",
    "Prefabs/Structures/Cultural/Chapels/Chapel_01/"
    "Chapel_01_white.et":
        "Prefabs/Structures/Cultural/Chapels/Chapel_01/Dst/"
        "Chapel_01_Ruin.et",
    "Prefabs/Structures/Cultural/Chapels/Chapel_01/"
    "Chapel_01_yellow.et":
        "Prefabs/Structures/Cultural/Chapels/Chapel_01/Dst/"
        "Chapel_01_Ruin.et",
    "Prefabs/Structures/Cultural/Churches/ChurchSmall_E_01/"
    "ChurchSmall_E_01.et":
        "Prefabs/Structures/Cultural/Churches/ChurchSmall_E_01/Dst/"
        "ChurchSmall_E_01_Ruin.et",
    "Prefabs/Structures/Cultural/Churches/Church_01/"
    "Church_01_blue.et":
        "Prefabs/Structures/Cultural/Churches/Church_01/Dst/"
        "Church_01_ruin.et",
    "Prefabs/Structures/Cultural/Churches/Church_01/"
    "Church_01_red.et":
        "Prefabs/Structures/Cultural/Churches/Church_01/Dst/"
        "Church_01_ruin.et",
    "Prefabs/Structures/Cultural/Churches/Church_01/"
    "Church_01_white.et":
        "Prefabs/Structures/Cultural/Churches/Church_01/Dst/"
        "Church_01_ruin.et",
    "Prefabs/Structures/Cultural/Churches/Church_01/"
    "Church_01_yellow.et":
        "Prefabs/Structures/Cultural/Churches/Church_01/Dst/"
        "Church_01_ruin.et",
    "Prefabs/Structures/Cultural/Nordic/"
    "SO_Kyrka_Landsort.et":
        "Prefabs/Structures/Cultural/Nordic/Dst/"
        "SO_Kyrka_Landsort_Ruin.et",
    "Prefabs/Structures/Houses/BIS_Retex/"
    "SFP_Retex_House_Wooden_E_1I01.et":
        "Prefabs/Structures/Houses/Wooden/House_Wooden_E_1I01/Dst/"
        "House_Wooden_E_1I01_Ruin.et",
    "Prefabs/Structures/Houses/Farm/FarmHouse_E_1L01/"
    "FarmHouse_E_1L01.et":
        "Prefabs/Structures/Houses/Farm/FarmHouse_E_1L01/Dst/"
        "FarmHouse_E_1L01_Ruin.et",
    "Prefabs/Structures/Houses/Farm/FarmHouse_E_1L01/"
    "FarmHouse_E_1L01_Green.et":
        "Prefabs/Structures/Houses/Farm/FarmHouse_E_1L01/Dst/"
        "FarmHouse_E_1L01_Ruin.et",
    "Prefabs/Structures/Houses/Farm/FarmHouse_E_1L01/"
    "FarmHouse_E_1L01_Wood.et":
        "Prefabs/Structures/Houses/Farm/FarmHouse_E_1L01/Dst/"
        "FarmHouse_E_1L01_Ruin.et",
    "Prefabs/Structures/Houses/Nordic/Dass/"
    "SO_Dass_01.et":
        "Prefabs/Structures/Houses/Nordic/Dass/Dst/"
        "SO_Dass_01_Ruin.et",
    "Prefabs/Structures/Houses/Nordic/Radhus/"
    "SO_Radhus_4.et":
        "Prefabs/Structures/Houses/Nordic/Radhus/Dst/"
        "SO_Radhus_4_Ruin.et",
    "Prefabs/Structures/Houses/Nordic/"
    "SO_FarmHouse_E_1L01_Falu.et":
        "Prefabs/Structures/Houses/Farm/FarmHouse_E_1L01/Dst/"
        "FarmHouse_E_1L01_Ruin.et",
    "Prefabs/Structures/Houses/Nordic/"
    "SO_House_Wooden_E_1I01_Falu.et":
        "Prefabs/Structures/Houses/Nordic/Dst/"
        "SO_House_Wooden_E_1I01_Ruin_Falu.et",
    "Prefabs/Structures/Houses/Nordic/"
    "SO_Lamellhus_3van.et":
        "Prefabs/Structures/Houses/Nordic/Dst/"
        "SO_Lamellhus_3van_Ruin.et",
    "Prefabs/Structures/Houses/Nordic/"
    "SO_Skola_Tegel.et":
        "Prefabs/Structures/Houses/Nordic/Dst/"
        "SO_Skola_Tegel_Ruin.et",
    "Prefabs/Structures/Houses/Nordic/Smahus/"
    "SO_Forrad_Liten_Falu.et":
        "Prefabs/Structures/Houses/Nordic/Smahus/Dst/"
        "SO_Forrad_Liten_Falu_Ruin.et",
    "Prefabs/Structures/Houses/Nordic/Smahus/"
    "SO_Garage_Gul.et":
        "Prefabs/Structures/Houses/Nordic/Smahus/Dst/"
        "SO_Garage_Gul_Ruin.et",
    "Prefabs/Structures/Houses/Nordic/Smahus/"
    "SO_Garage_Vit.et":
        "Prefabs/Structures/Houses/Nordic/Smahus/Dst/"
        "SO_Garage_Vit_Ruin.et",
    "Prefabs/Structures/Houses/Nordic/Smahus/"
    "SO_Vedbod_Falu.et":
        "Prefabs/Structures/Houses/Shed/Shed_03/Dst/"
        "Shed_03_Ruin.et",
    "Prefabs/Structures/Houses/Nordic/Villa60/"
    "SO_Villa60_PanelBrun.et":
        "Prefabs/Structures/Houses/Nordic/Villa60/Dst/"
        "SO_Villa60_PanelBrun_Ruin.et",
    "Prefabs/Structures/Houses/Nordic/Villa60/"
    "SO_Villa60_PanelGul.et":
        "Prefabs/Structures/Houses/Nordic/Villa60/Dst/"
        "SO_Villa60_PanelGul_Ruin.et",
    "Prefabs/Structures/Houses/Nordic/Villa60/"
    "SO_Villa60_TegelRod.et":
        "Prefabs/Structures/Houses/Nordic/Villa60/Dst/"
        "SO_Villa60_TegelRod_Ruin.et",
    "Prefabs/Structures/Houses/Shed/Shed_01/"
    "Shed_01.et":
        "Prefabs/Structures/Houses/Shed/Shed_01/Dst/"
        "Shed_01_Ruin.et",
    "Prefabs/Structures/Houses/Town/House_Town_E_2I01/"
    "House_Town_E_2I01.et":
        "Prefabs/Structures/Houses/Town/House_Town_E_2I01/Dst/"
        "House_Town_E_2I01_Ruin.et",
    "Prefabs/Structures/Houses/Town/House_Town_E_2I01/"
    "House_Town_E_2I01_orange.et":
        "Prefabs/Structures/Houses/Town/House_Town_E_2I01/Dst/"
        "House_Town_E_2I01_Ruin.et",
    "Prefabs/Structures/Houses/Villa/Villa_E_2I01/"
    "Villa_E_2I01.et":
        "Prefabs/Structures/Houses/Villa/Villa_E_2I01/Dst/"
        "Villa_E_2I01_Ruin.et",
    "Prefabs/Structures/Houses/Villa/Villa_E_2I01/"
    "Villa_E_2I01_Police.et":
        "Prefabs/Structures/Houses/Villa/Villa_E_2I01/Dst/"
        "Villa_E_2I01_Ruin.et",
    "Prefabs/Structures/Houses/Village/HouseAddon_Garage_E_01/"
    "HouseAddon_Garage_E_01.et":
        "Prefabs/Structures/Houses/Village/HouseAddon_Garage_E_01/Dst/"
        "HouseAddon_Garage_E_01_Ruin.et",
    "Prefabs/Structures/Houses/Village/House_Village_E_1I01/"
    "House_Village_E_1I01.et":
        "Prefabs/Structures/Houses/Village/House_Village_E_1I01/Dst/"
        "House_Village_E_1I01_ruin.et",
    "Prefabs/Structures/Houses/Wooden/House04/"
    "House_House04_Front.et":
        "Prefabs/Structures/Houses/Village/House_Village_E_1I03/Dst/"
        "House_Village_E_1I03_Ruin.et",
    "Prefabs/Structures/Houses/Wooden/House04/"
    "House_House04_Yellow_Front.et":
        "Prefabs/Structures/Houses/Village/House_Village_E_1I03/Dst/"
        "House_Village_E_1I03_Ruin.et",
    "Prefabs/Structures/Industrial/Houses/FactoryHall_E_01/"
    "FactoryHall_E_01.et":
        "Prefabs/Structures/Industrial/Houses/FactoryHall_E_01/Dst/"
        "FactoryHall_E_01_Ruin.et",
    "Prefabs/Structures/Industrial/Houses/Office_E_01/"
    "Office_E_01.et":
        "Prefabs/Structures/Industrial/Houses/Office_E_01/Dst/"
        "Office_E_01_Ruin.et",
    "Prefabs/Structures/Industrial/Houses/Warehouse_01/"
    "Warehouse_01.et":
        "Prefabs/Structures/Industrial/Houses/Warehouse_01/Dst/"
        "Warehouse_01_Ruin.et",
    "Prefabs/Structures/Industrial/Nordic/Fabrik/"
    "SO_Fabrik.et":
        "Prefabs/Structures/Industrial/Nordic/Fabrik/Dst/"
        "SO_Fabrik_Ruin.et",
    "Prefabs/Structures/Industrial/Nordic/Maskinhall/"
    "SO_Maskinhall_Falu.et":
        "Prefabs/Structures/Industrial/Nordic/Maskinhall/Dst/"
        "SO_Maskinhall_Falu_Ruin.et",
    "Prefabs/Structures/Industrial/Nordic/Maskinhall/"
    "SO_Maskinhall_Ljusgra.et":
        "Prefabs/Structures/Industrial/Nordic/Maskinhall/Dst/"
        "SO_Maskinhall_Ljusgra_Ruin.et",
    "Prefabs/Structures/Infrastructure/Nordic/Sjobod/"
    "SO_Sjobod_01.et":
        "Prefabs/Structures/Infrastructure/Nordic/Sjobod/Dst/"
        "SO_Sjobod_01_Ruin.et",
    "Prefabs/Structures/Infrastructure/Nordic/Sjobod/"
    "SO_Sjobod_01_Gra.et":
        "Prefabs/Structures/Infrastructure/Nordic/Sjobod/Dst/"
        "SO_Sjobod_01_Gra_Ruin.et",
    "Prefabs/Structures/Infrastructure/Nordic/Sjobod/"
    "SO_Sjobod_01_Gul.et":
        "Prefabs/Structures/Infrastructure/Nordic/Sjobod/Dst/"
        "SO_Sjobod_01_Gul_Ruin.et",
    "Prefabs/Structures/Infrastructure/Nordic/Sjobod/"
    "SO_Sjobod_01_Vit.et":
        "Prefabs/Structures/Infrastructure/Nordic/Sjobod/Dst/"
        "SO_Sjobod_01_Vit_Ruin.et",
    "Prefabs/Structures/Infrastructure/Nordic/Station/"
    "SO_Station_01.et":
        "Prefabs/Structures/Infrastructure/Nordic/Station/Dst/"
        "SO_Station_01_Ruin.et",
    "Prefabs/Structures/Infrastructure/Nordic/Station/"
    "SO_Station_01_Rod.et":
        "Prefabs/Structures/Infrastructure/Nordic/Station/Dst/"
        "SO_Station_01_Ruin.et",
    "Prefabs/Structures/Infrastructure/Power/TransformerSubstation_01/"
    "TransformerSubstation_01.et":
        "Prefabs/Structures/Infrastructure/Power/TransformerSubstation_01/Dst/"
        "TransformerSubstation_01_Ruin.et",
    "Prefabs/Structures/Military/Bunkers/ShelterMilitary_E_01/"
    "ShelterMilitary_E_01.et":
        "Prefabs/Structures/Military/Bunkers/ShelterMilitary_E_01/"
        "ShelterMilitary_E_01_Ruin.et",
    "Prefabs/Structures/Military/Bunkers/ShelterMilitary_E_01/"
    "ShelterMilitary_E_01_long.et":
        "Prefabs/Structures/Military/Bunkers/ShelterMilitary_E_01/"
        "ShelterMilitary_E_01_long_Ruin.et",
    "Prefabs/Structures/Military/Houses/Barracks_01/"
    "Barracks_01_military_camo.et":
        "Prefabs/Structures/Military/Houses/Barracks_01/"
        "Barracks_01_Ruin.et",
    "Prefabs/Structures/Military/Houses/Barracks_01/"
    "Barracks_01_military_white.et":
        "Prefabs/Structures/Military/Houses/Barracks_01/"
        "Barracks_01_Ruin.et",
    "Prefabs/Structures/Military/Houses/Barracks_01/"
    "Barracks_01_military_yellow.et":
        "Prefabs/Structures/Military/Houses/Barracks_01/"
        "Barracks_01_Ruin.et",
    "Prefabs/Structures/Military/Houses/Barracks_E_02/"
    "Barracks_E_02.et":
        "Prefabs/Structures/Military/Houses/Barracks_E_02/Dst/"
        "Barracks_E_02_Ruin.et",
    "Prefabs/Structures/Military/Houses/Barracks_E_02/"
    "Barracks_E_02_camo.et":
        "Prefabs/Structures/Military/Houses/Barracks_E_02/Dst/"
        "Barracks_E_02_Ruin.et",
    "Prefabs/Structures/Military/Houses/Cafeteria_E_01/"
    "Cafeteria_E_01_camo.et":
        "Prefabs/Structures/Military/Houses/Cafeteria_E_01/Dst/"
        "Cafeteria_E_01_Ruin.et",
    "Prefabs/Structures/Military/Houses/Cafeteria_E_01/"
    "Cafeteria_E_01_white.et":
        "Prefabs/Structures/Military/Houses/Cafeteria_E_01/Dst/"
        "Cafeteria_E_01_Ruin.et",
    "Prefabs/Structures/Military/Houses/Cafeteria_E_01/"
    "Cafeteria_E_01_yellow.et":
        "Prefabs/Structures/Military/Houses/Cafeteria_E_01/Dst/"
        "Cafeteria_E_01_Ruin.et",
    "Prefabs/Structures/Military/Houses/ClubMilitary_01/"
    "ClubMilitary_E_01.et":
        "Prefabs/Structures/Military/Houses/ClubMilitary_01/Dst/"
        "ClubMilitary_01_Ruin.et",
    "Prefabs/Structures/Military/Houses/GarageMilitary_E_01/"
    "GarageMilitary_E_01.et":
        "Prefabs/Structures/Military/Houses/GarageMilitary_E_01/"
        "GarageMilitary_E_01_Ruin.et",
    "Prefabs/Structures/Military/Houses/GarageMilitary_E_01/"
    "GarageMilitary_E_01_V1.et":
        "Prefabs/Structures/Military/Houses/GarageMilitary_E_01/"
        "GarageMilitary_E_01_Ruin.et",
    "Prefabs/Structures/Military/Houses/GarageMilitary_E_01/"
    "GarageMilitary_E_01_V2.et":
        "Prefabs/Structures/Military/Houses/GarageMilitary_E_01/"
        "GarageMilitary_E_01_Ruin.et",
    "Prefabs/Structures/Military/Houses/GuardHouse_01/"
    "GuardHouse_01.et":
        "Prefabs/Structures/Military/Houses/GuardHouse_01/"
        "GuardHouse_01_Ruin.et",
    "Prefabs/Structures/Military/Houses/GuardHouse_01/"
    "GuardHouse_01_beige.et":
        "Prefabs/Structures/Military/Houses/GuardHouse_01/"
        "GuardHouse_01_Ruin.et",
    "Prefabs/Structures/Military/Houses/GuardHouse_02/"
    "GuardHouse_02.et":
        "Prefabs/Structures/Military/Houses/GuardHouse_02/"
        "GuardHouse_02_Ruin.et",
    "Prefabs/Structures/Military/Houses/ShedMilitary_01/"
    "ShedMilitary_E_01.et":
        "Prefabs/Structures/Military/Houses/ShedMilitary_01/Dst/"
        "ShedMilitary_E_01_Ruin.et",
    "Prefabs/Structures/Recreation/Gym_02/"
    "Gym_E_02.et":
        "Prefabs/Structures/Recreation/Gym_02/Dst/"
        "Gym_E_02_ruin.et",
    "Prefabs/Structures/Services/Fire/FireStation_E_01/"
    "FireStation_E_01.et":
        "Prefabs/Structures/Services/Fire/FireStation_E_01/"
        "FireStation_E_01_Ruin.et",
    "Prefabs/Structures/Services/Fire/FireStation_E_01/"
    "FireStation_E_01_white.et":
        "Prefabs/Structures/Services/Fire/FireStation_E_01/"
        "FireStation_E_01_Ruin.et",
    "Prefabs/Structures/Services/Government/MunicipalOffice_E_01/"
    "MunicipalOffice_E_01.et":
        "Prefabs/Structures/Services/Government/MunicipalOffice_E_01/Dst/"
        "MunicipalOffice_E_01_Ruin.et",
    "Prefabs/Structures/Services/Government/MunicipalOffice_E_01/"
    "MunicipalOffice_E_01_beige.et":
        "Prefabs/Structures/Services/Government/MunicipalOffice_E_01/Dst/"
        "MunicipalOffice_E_01_Ruin.et",
    "Prefabs/Structures/Services/Government/MunicipalOffice_E_01/"
    "MunicipalOffice_E_01_school.et":
        "Prefabs/Structures/Services/Government/MunicipalOffice_E_01/Dst/"
        "MunicipalOffice_E_01_Ruin.et",
    "Prefabs/Structures/Services/Government/MunicipalOffice_E_01/"
    "MunicipalOffice_E_01_school_v2.et":
        "Prefabs/Structures/Services/Government/MunicipalOffice_E_01/Dst/"
        "MunicipalOffice_E_01_Ruin.et",
    "Prefabs/Structures/Services/Hotels/MountainHotel_01/"
    "MountainHotel_01_green.et":
        "Prefabs/Structures/Services/Hotels/MountainHotel_01/Dst/"
        "MountainHotel_01_Ruin.et",
    "Prefabs/Structures/Services/Hotels/MountainHotel_01/"
    "MountainHotel_01_red.et":
        "Prefabs/Structures/Services/Hotels/MountainHotel_01/Dst/"
        "MountainHotel_01_Ruin.et",
}


# A ruin may reach this far past its building's box, on any side. The game's
# own reach 1.9 m at most (measured, above); House04's reaches 8.8 m.
BUILDING_RUIN_MAX_OVERHANG_M = 3.0

_VILLA = "Prefabs/Structures/Houses/Villa/Villa_E_2I01/Villa_E_2I01.et"
_TOWN_HOUSE = "Prefabs/Structures/Houses/Town/House_Town_E_2I01/House_Town_E_2I01.et"
_VILLAGE_HOUSE = "Prefabs/Structures/Houses/Village/House_Village_E_1I01/House_Village_E_1I01.et"
_FALU_SHED = "Prefabs/Structures/Houses/Nordic/Smahus/SO_Forrad_Liten_Falu.et"
_SFP_VILLA = "Prefabs/Structures/Houses/Wooden/House01/sfp_house_01_{}.et"

# Building -> the buildings whose ruins it borrows; one is picked per house
# (``building_ruin(path, pick)``). The choices (2026-12-29):
#   * the SFP villa (15.9 x 10.8 m, six colours; no ruin): the base game's
#     villa (ruin 13.6 x 11.1 m) and its town house (ruin 16.4 x 12.4 m).
#   * SFP House04 (12.5 x 11.5 m; names a ruin of the wrong model): the
#     base game's villa and its village house (ruin 12.1 x 8.4 m).
#     All base game, so no dependency.
#   * Swedish Objects' carport, storage shed and friggebod (no ruin): that
#     pack's small falu red shed, the same size as the storage shed. Its
#     planks lie 6.5 x 6.1 m.
BUILDING_RUIN_STAND_IN: dict[str, tuple[str, ...]] = {
    **{_SFP_VILLA.format(colour): (_VILLA, _TOWN_HOUSE)
       for colour in ("Blue", "Gray", "Pink", "Red", "White", "Yellow")},
    "Prefabs/Structures/Houses/Wooden/House04/House_House04_Front.et":
        (_VILLA, _VILLAGE_HOUSE),
    "Prefabs/Structures/Houses/Wooden/House04/House_House04_Yellow_Front.et":
        (_VILLA, _VILLAGE_HOUSE),
    "Prefabs/Structures/Houses/Nordic/Smahus/SO_Carport_01.et": (_FALU_SHED,),
    "Prefabs/Structures/Houses/Nordic/Smahus/SO_Forrad_Falu.et": (_FALU_SHED,),
    "Prefabs/Structures/Houses/Nordic/Smahus/SO_Friggebod_Falu.et": (_FALU_SHED,),
}

# Left standing on a "Ruins only" map: no ruin of its own, and none fits.
BUILDING_RUIN_KEPT: frozenset[str] = frozenset({
    "Prefabs/Structures/Military/Bunkers/Bunker_01/Bunker_01_1fp.et",
})


@dataclass(frozen=True)
class BuildingRuin:
    """What the layer writes in place of a building on a "Ruins only" map."""

    path: str
    guid: str
    entity_class: str
    relative_y: bool
    addon: str | None       # the ``config.object_packs`` key it depends on
    model: str              # the building prefab this is the ruin of
    stand_in: bool          # ``model`` is not the building: placed by its own box


def building_ruin(building_path: str | None, pick: int = 0) -> BuildingRuin | None:
    """The ruin a catalogued building is written as, or ``None`` for one
    that is left standing (``BUILDING_RUIN_KEPT``) and for an unknown path.

    ``pick`` chooses among a building's stand-ins (any integer, taken modulo
    their number); it changes nothing for a building with a ruin of its own.
    """
    if not building_path or building_path in BUILDING_RUIN_KEPT:
        return None
    lenders = BUILDING_RUIN_STAND_IN.get(building_path)
    lender = lenders[int(pick) % len(lenders)] if lenders else None
    path = BUILDING_OWN_RUIN.get(lender or building_path)
    if path is None:
        return None
    return BuildingRuin(
        path=path,
        guid=BUILDING_RUIN_GUIDS[path],
        entity_class=BUILDING_RUIN_CLASS[path],
        relative_y=BUILDING_RUIN_RELATIVE_Y[path],
        addon=BUILDING_RUIN_ADDON.get(path),
        model=lender or building_path,
        stand_in=lender is not None,
    )


def ruin_overhang_m(building_path: str, ruin_path: str) -> float:
    """How far the ruin's box reaches past the building's, on the worst side,
    with both at the same origin and yaw (negative: it lies inside)."""
    (w, d) = BUILDING_PREFAB_FOOTPRINT_M[building_path]
    (cx, cz) = BUILDING_PREFAB_CENTRE_M.get(building_path, (0.0, 0.0))
    (rw, rd), (rcx, rcz) = BUILDING_RUIN_BOX_M[ruin_path]
    return max(
        (rcx + rw / 2) - (cx + w / 2), (cx - w / 2) - (rcx - rw / 2),
        (rcz + rd / 2) - (cz + d / 2), (cz - d / 2) - (rcz - rd / 2),
    )


def ruin_placement(
    ruin: BuildingRuin,
    building_path: str,
    yaw_deg: float,
    origin_xz: tuple[float, float],
    centre_xz: tuple[float, float],
) -> tuple[float, tuple[float, float]]:
    """``(yaw, (x, z))`` to write for ``ruin`` in place of the building at
    ``origin_xz`` (its origin) / ``centre_xz`` (its box centre), turned
    ``yaw_deg``.

    A building's own ruin takes the building's origin and yaw, as in the
    game. A stand-in is another model: its box centre goes on the building's
    and its long side along the building's long side.
    """
    if not ruin.stand_in:
        return yaw_deg, origin_xz
    w, d = BUILDING_PREFAB_FOOTPRINT_M[building_path]
    (rw, rd), (rcx, rcz) = BUILDING_RUIN_BOX_M[ruin.path]
    turn = 0.0 if (w >= d) == (rw >= rd) else 90.0
    yaw = written_yaw_deg((float(yaw_deg) + turn + 180.0) % 360.0 - 180.0)
    east, north = local_to_world(rcx, rcz, yaw)
    return yaw, (centre_xz[0] - east, centre_xz[1] - north)


def ruin_layer_y(ruin: BuildingRuin, ground_altitude_m: float) -> float:
    """The Y to write in a ruin's layer ``coords``, given the altitude of
    the ground under its origin.

    A ruin stands as high above the ground as the building it is the ruin of
    (``ruin.model``) would: that building's floor lift, 0 for most. For an
    absolute ruin (all of them, measured) that is added to the altitude; one
    that carried ``RELATIVE_Y`` would get the height above the ground alone.
    """
    above = building_floor_lift_m(ruin.model) - building_sink_m(ruin.model)
    if ruin.relative_y:
        return round(above, 2)
    return float(ground_altitude_m) + above


def _check_tables() -> None:
    """Import-time invariants: a ruin written with a missing GUID, class,
    flag or box would be a silent hole in the layer or a ruin in the air."""
    ruins = set(BUILDING_RUIN_GUIDS)
    for name, table in (("CLASS", BUILDING_RUIN_CLASS),
                        ("RELATIVE_Y", BUILDING_RUIN_RELATIVE_Y),
                        ("BOX_M", BUILDING_RUIN_BOX_M)):
        if set(table) != ruins:
            raise RuntimeError(
                f"config.building_ruins: BUILDING_RUIN_{name} and "
                f"BUILDING_RUIN_GUIDS name different ruins: "
                f"{sorted(set(table) ^ ruins)}")
    if set(BUILDING_OWN_RUIN.values()) != ruins:
        raise RuntimeError(
            "config.building_ruins: BUILDING_OWN_RUIN and BUILDING_RUIN_GUIDS "
            f"disagree: {sorted(set(BUILDING_OWN_RUIN.values()) ^ ruins)}")
    known = set(BUILDING_PREFAB_GUIDS)
    stray = (set(BUILDING_OWN_RUIN) | set(BUILDING_RUIN_STAND_IN) | BUILDING_RUIN_KEPT) - known
    if stray:
        raise RuntimeError(
            f"config.building_ruins: not catalogued buildings: {sorted(stray)}")
    lenders = {m for group in BUILDING_RUIN_STAND_IN.values() for m in group}
    if not all(BUILDING_RUIN_STAND_IN.values()) or lenders - set(BUILDING_OWN_RUIN):
        raise RuntimeError(
            "config.building_ruins: a stand-in must name at least one "
            f"building with a ruin of its own: {sorted(lenders - set(BUILDING_OWN_RUIN))}")
    sunk = sorted(m for m in set(BUILDING_OWN_RUIN) if building_sink_m(m) > 0
                  and m not in BUILDING_RUIN_STAND_IN)
    lenders_sunk = sorted(m for m in lenders if building_sink_m(m) > 0)
    if sunk or lenders_sunk:
        raise RuntimeError(
            "config.building_ruins: a building that is set into the ground "
            f"has a ruin written at its height: {sunk + lenders_sunk}. Rubble "
            "is low; decide where that ruin stands before shipping it.")
    for building in known:
        if building in BUILDING_RUIN_KEPT:
            continue
        for pick in range(len(BUILDING_RUIN_STAND_IN.get(building, (None,)))):
            ruin = building_ruin(building, pick)
            if ruin is None:
                raise RuntimeError(
                    f"config.building_ruins: {building} has no ruin, no "
                    "stand-in and is not in BUILDING_RUIN_KEPT")
            # A stand-in must not bring an addon the building does not have.
            if ruin.addon and ruin.addon != BUILDING_PREFAB_ADDON.get(building):
                raise RuntimeError(
                    f"config.building_ruins: the ruin of {building} is from "
                    f"{ruin.addon}, the building is not")


_check_tables()
