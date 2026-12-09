"""Power-line wire prefab (#365, shared by the rail catenary and the #361 power lines)."""

# Every PowerlineEntity in Everon (2 257), Arland (353) and Cain (1 150) is an
# instance of this prefab (lane H census, 2026-12-09). Through Powerline_Base.et
# ({C5BE4148D6331200}) it adds FirstDestructionPhase and LastDestructionPhase
# (Threshold 0), so the wire itself can be destroyed. GUID checked against the
# game's resourceDatabase.rdb.
POWERLINE_WIRE_CLASS = "PowerlineEntity"
POWERLINE_WIRE_GUID = "613763D114E7CD1C"
POWERLINE_WIRE_PATH = "Prefabs/WEGenerators/Powerline/Powerline.et"
