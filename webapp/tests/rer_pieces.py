"""
Ground truth for the Rail Enfusion Redux pieces the track is chained from
(#355 step 2, config/rail_track.py).

Reads the addon itself: path -> GUID from its ``resourceDatabase.rdb``, and
the connection points from each prefab's ``RER_PointsComponent`` in the
unpacked ``data.pak`` (a ``New`` prefab inherits them from its ``Old``
parent). ``fixtures/rer_pieces.json`` keeps a snapshot, so the comparison with
the config also runs where the addon is not installed.

    # compare config with the addon
    python -m tests.rer_pieces --rer-dir <...>/RailEnfusionRedux_5DE612963E4B005A --unpacked <dir>

    # refresh the snapshot after a mod update (and re-measure in Workbench)
    python -m tests.rer_pieces --rer-dir <...> --unpacked <...> --write

``RER_DIR`` and ``RER_UNPACKED_DIR`` are the defaults. Not runtime code.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

SNAPSHOT_PATH = Path(__file__).parent / "fixtures" / "rer_pieces.json"

_PARENT = re.compile(r'^\w+\s*:\s*"\{([0-9A-F]{16})\}([^"]+)"', re.M)
_VEC = {
    "start": re.compile(r"startPosition\s+(\S+)\s+(\S+)\s+(\S+)"),
    "end": re.compile(r"endPosition\s+(\S+)\s+(\S+)\s+(\S+)"),
}
_ROT = {
    "start_rot": re.compile(r"startRotation\s+\S+\s+(\S+)\s+\S+"),
    "end_rot": re.compile(r"endRotation\s+\S+\s+(\S+)\s+\S+"),
}


def config_pieces() -> dict:
    """What config/rail_track.py holds, in the snapshot's form."""
    from config.rail_track import RAIL_PIECES, RAIL_TURNOUT_DIVERGE

    out = {
        key: {
            "path": p.path, "guid": p.guid,
            "start": list(p.start), "end": list(p.end),
            "start_rot": p.start_rot, "end_rot": p.end_rot,
        }
        for key, p in sorted(RAIL_PIECES.items())
    }
    # A turnout's second RER_PointsComponent: the diverging leg (#360).
    for p in RAIL_TURNOUT_DIVERGE.values():
        out[p.key] = {
            "path": p.path, "guid": p.guid, "leg": 1,
            "start": list(p.start), "end": list(p.end),
            "start_rot": p.start_rot, "end_rot": p.end_rot,
        }
    return dict(sorted(out.items()))


def _find(unpacked: Path, rel: str) -> Path | None:
    """``rel`` under ``unpacked``, matching each part without case (RER's
    prefabs name their parent ``.../old/...``; the folder is ``Old``)."""
    here = unpacked
    for part in rel.split("/"):
        if not here.is_dir():
            return None
        match = next((c for c in here.iterdir() if c.name.lower() == part.lower()), None)
        if match is None:
            return None
        here = match
    return here


def _points(unpacked: Path, rel: str, depth: int = 0, leg: int = 0) -> dict:
    """The connection points of the prefab at ``rel``, from it or its
    parents: those of its ``leg``-th ``RER_PointsComponent`` (a turnout has
    two: the straight leg, then the diverging one)."""
    path = _find(unpacked, rel)
    if path is None or depth > 5:
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    out: dict = {}
    blocks = text.split("RER_PointsComponent")[1:]
    if len(blocks) > leg:
        block = blocks[leg]
        for key, rx in _VEC.items():
            m = rx.search(block)
            if m:
                out[key] = [float(v) for v in m.groups()]
        for key, rx in _ROT.items():
            m = rx.search(block)
            out[key] = float(m.group(1)) if m else 0.0
    if "start" in out and "end" in out:
        return out
    parent = _PARENT.search(text)
    if parent is None:
        return out
    inherited = _points(unpacked, parent.group(2), depth + 1, leg)
    inherited.update({k: v for k, v in out.items() if k in ("start", "end")})
    return inherited


def addon_pieces(rer_dir: Path, unpacked: Path) -> dict:
    """The pieces config names, as the addon defines them."""
    from tests.vanilla_resources import parse_rdb_entries

    database = parse_rdb_entries(Path(rer_dir) / "resourceDatabase.rdb")
    out = {}
    for key, piece in config_pieces().items():
        pts = _points(Path(unpacked), piece["path"], leg=piece.get("leg", 0))
        out[key] = {
            **({"leg": piece["leg"]} if "leg" in piece else {}),
            "path": piece["path"],
            "guid": database.get(piece["path"]),
            "start": pts.get("start"), "end": pts.get("end"),
            "start_rot": pts.get("start_rot", 0.0), "end_rot": pts.get("end_rot", 0.0),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rer-dir", default=os.environ.get("RER_DIR"))
    ap.add_argument("--unpacked", default=os.environ.get("RER_UNPACKED_DIR"))
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if not args.rer_dir or not args.unpacked:
        ap.error("--rer-dir and --unpacked (or RER_DIR / RER_UNPACKED_DIR) are needed")
    found = addon_pieces(Path(args.rer_dir), Path(args.unpacked))
    if args.write:
        SNAPSHOT_PATH.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {SNAPSHOT_PATH}")
        return 0
    bad = {k: (v, config_pieces()[k]) for k, v in found.items() if v != config_pieces()[k]}
    for key, (addon, conf) in bad.items():
        print(f"{key}: addon {addon} != config {conf}")
    print("config matches the addon" if not bad else f"{len(bad)} piece(s) differ")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
