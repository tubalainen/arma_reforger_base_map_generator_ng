"""Trees in a `.wst` streaming file (#740): the layer text without them.

The Map Importer builds ``Worlds/<map>.wst`` from ``vegetation.layer`` with
Workbench's ``-builddata`` and then swaps in a copy of the layer without
its trees, so they are not loaded twice (import_manifest.json,
``forests.wst``). ``strip_trees`` makes that copy; ``count_trees`` counts
what the build will count.

Measured on Workbench / game 1.9.0.42 (docs/plans/TREE_STORAGE_740.md):
``-builddata`` puts every entity of class ``Tree`` (and
``SCR_IndestructibleEnvironmentalEntity``) into the ``.wst``, and its log
line ``streamable <bytes> <N>`` gives N. On a 2 km imported map N was
32 782, exactly the ``Tree`` entities of its vegetation layer, the
top-level ones (height above ground) at the terrain height to 0.25 m.
"""
from __future__ import annotations

import re

# A block that is one tree, or a group of trees of one prefab.
_TREE_HEAD = re.compile(r'^\s*(\$grp\s+)?Tree\s*:\s*"')
_GRP_HEAD = re.compile(r'^\s*\$grp\s+Tree\s*:\s*"')


def _opens(line: str) -> int:
    return line.count("{") - line.count("}")


def strip_trees(text: str) -> str:
    """``text`` (layer text) without its ``Tree`` entities.

    A ``Tree`` block, or a ``$grp Tree`` block, is dropped whole. A bare
    ``{ … }`` children block left with nothing in it is dropped too, so a
    generator keeps its own lines and loses only the block its trees were
    in. Everything else is kept as written, comments included.

    Line based: the layers are written one brace change per line, as
    Workbench saves them.
    """
    out: list[str] = []
    # Open blocks we kept: (index of the opening line in `out`, bare).
    stack: list[tuple[int, bool]] = []
    skip_depth = 0
    for line in text.split("\n"):
        if skip_depth:
            skip_depth += _opens(line)
            continue
        if _TREE_HEAD.match(line):
            depth = _opens(line)
            if depth > 0:
                skip_depth = depth
            continue
        delta = _opens(line)
        stripped = line.strip()
        if delta > 0:
            out.append(line)
            for _ in range(delta):
                stack.append((len(out) - 1, stripped == "{"))
            continue
        if delta < 0 and stripped == "}" and stack:
            start, bare = stack.pop()
            if bare and start == len(out) - 1:
                out.pop()          # an empty children block: drop both lines
                continue
            out.append(line)
            continue
        for _ in range(-delta):
            if stack:
                stack.pop()
        out.append(line)
    return "\n".join(out)


def count_trees(text: str) -> int:
    """How many ``Tree`` entities ``text`` holds: one per ``Tree`` block,
    one per member of a ``$grp Tree`` block."""
    count = 0
    # Kind of each open block: "grp", "tree" or "other".
    stack: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if _GRP_HEAD.match(line):
            kind = "grp"
        elif _TREE_HEAD.match(line):
            kind = "tree"
            count += 1
        elif stripped == "{" and stack and stack[-1] == "grp":
            kind = "tree"
            count += 1
        else:
            kind = "other"
        delta = _opens(line)
        if delta > 0:
            stack.extend([kind] * delta)
        else:
            for _ in range(-delta):
                if stack:
                    stack.pop()
    return count
