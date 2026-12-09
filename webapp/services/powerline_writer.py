"""Layer text for power-line wires (#365).

One writer for every wire the generator emits: the rail catenary (#357) and
the power lines (#361). A wire is a top-level ``PowerlineEntity`` instance of
the base-game ``Powerline.et`` prefab, at absolute coordinates, with its cables
given relative to those coordinates.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from config.powerline import POWERLINE_WIRE_CLASS, POWERLINE_WIRE_GUID, POWERLINE_WIRE_PATH

Vec3 = Sequence[float]


def cable_id(base: int, span: int, k: int) -> str:
    """The cable's id: ``base + (span << 4) + k`` as 16 hex digits.
    Each caller passes its own base so ids never collide across layers."""
    return f"{base + (span << 4) + k:016X}"


def wire_entity_text(name: str, coords: Vec3, cables: Iterable[tuple[Vec3, Vec3]],
                     span: int, id_base: int, material: str | None = None) -> str:
    """One wire span as layer text. ``cables`` holds (start, end) points
    relative to ``coords``; ``material`` overrides the prefab's wire material."""
    x, y, z = coords
    body = [f'{POWERLINE_WIRE_CLASS} : "{{{POWERLINE_WIRE_GUID}}}{POWERLINE_WIRE_PATH}" {{ // {name}',
            f" coords {x:.3f} {y:.3f} {z:.3f}"]
    if material:
        body.append(f' Material "{material}"')
    body.append(" Cables {")
    for k, (a, b) in enumerate(cables):
        body += [f'  Cable "{{{cable_id(id_base, span, k)}}}" {{',
                 f"   StartPoint {a[0]:.3f} {a[1]:.3f} {a[2]:.3f}",
                 f"   EndPoint {b[0]:.3f} {b[1]:.3f} {b[2]:.3f}",
                 "  }"]
    body += [" }", "}"]
    return "\n".join(body)
