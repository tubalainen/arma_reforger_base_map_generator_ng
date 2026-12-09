"""The shared wire writer (#365)."""

from services.powerline_writer import cable_id, wire_entity_text


def test_a_wire_is_a_powerline_prefab_instance_with_its_cables():
    text = wire_entity_text("Wire_01_0003", (10.0, 20.5, 30.25),
                            [((0, 7.62, 0), (40, 7.0, 1)), ((0, 5.91, 0), (40, 5.3, 1))],
                            span=2, id_base=0x5A1E000000000000,
                            material="{E04805CCCB109E42}Assets/x/Catenary_01_wire.emat")
    lines = text.split("\n")
    assert lines[0] == ('PowerlineEntity : "{613763D114E7CD1C}Prefabs/WEGenerators/Powerline/Powerline.et" '
                        '{ // Wire_01_0003')
    assert lines[1] == " coords 10.000 20.500 30.250"
    assert lines[2] == ' Material "{E04805CCCB109E42}Assets/x/Catenary_01_wire.emat"'
    # The catenary's cable ids are unchanged from v1.31.0: 0x5A1E… + (span << 4) + k.
    assert '  Cable "{5A1E000000000020}" {' in lines
    assert '  Cable "{5A1E000000000021}" {' in lines
    assert "   StartPoint 0.000 7.620 0.000" in lines and "   EndPoint 40.000 5.300 1.000" in lines
    assert text.count("{") == text.count("}")


def test_no_material_line_keeps_the_prefabs_own():
    text = wire_entity_text("W", (0, 0, 0), [((0, 0, 0), (1, 0, 0))], span=0, id_base=0x50E1000000000000)
    assert "Material" not in text
    assert '  Cable "{50E1000000000000}" {' in text


def test_cable_ids_of_two_callers_never_collide():
    rail = {cable_id(0x5A1E000000000000, s, k) for s in range(500) for k in range(2)}
    power = {cable_id(0x50E1000000000000, s, k) for s in range(500) for k in range(4)}
    assert len(rail) == 1000 and len(power) == 2000 and not rail & power
