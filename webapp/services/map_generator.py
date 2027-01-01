"""
Map generation orchestrator.

Coordinates the full pipeline from polygon input to Arma Reforger export:
1. Country detection
2. Elevation data acquisition
3. OSM feature extraction
4. Heightmap generation (with road flattening + water leveling)
5. Surface mask generation
6. Satellite imagery download
7. Road processing
8. Feature extraction
9. Export packaging

Each step is implemented as an independent function for testability.
The orchestrator (run_generation) coordinates them and tracks progress.
"""

import asyncio
import contextlib
import json
import logging
import math
import os
import secrets
import shutil
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from services import memory_probe

logger = logging.getLogger(__name__)

# Job ID length in bytes (16 bytes = 128 bits of entropy, URL-safe base64 encoded)
JOB_ID_BYTES = 16


def _env_minutes(name: str, default: float) -> float:
    """A positive number of minutes from the environment, else the default."""
    raw = os.getenv(name, "").strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        value = default
    return value if value > 0 else default


# Wall-clock limit for one generation (#282). A job hung on an upstream (the
# STAC Bild orthophoto stall, a WCS that never answers) used to stay "running"
# for ever, so its partial output was never deleted. Generous on purpose: a
# normal map takes a few minutes, and killing a slow but healthy job is worse
# than keeping a hung one a while. Override with JOB_TIMEOUT_MINUTES in .env.
JOB_TIMEOUT_MINUTES = _env_minutes("JOB_TIMEOUT_MINUTES", 60)


# ---------------------------------------------------------------------------
# Job model and storage
# ---------------------------------------------------------------------------

# Switches the sidebar no longer has. An old client (a cached page) may still
# send them: they are accepted and dropped, so they never reach metadata.json
# looking as if they did something. "Level water bodies" (#324) never did:
# the water is always levelled.
_RETIRED_FEATURE_OPTIONS = ("water_level",)


def _without_retired_options(options) -> dict:
    """``options`` without the retired feature switches (a copy)."""
    if not isinstance(options, dict):
        return {}
    features = options.get("features")
    if not isinstance(features, dict):
        return dict(options)
    return {
        **options,
        "features": {k: v for k, v in features.items() if k not in _RETIRED_FEATURE_OPTIONS},
    }


def road_flatten_requested(options) -> bool:
    """Does the run level the ground under roads? The sidebar's "Flatten
    terrain along roads" switch, sent as ``options["features"]["road_flatten"]``
    (#324). Missing counts as yes; only an explicit ``False`` turns it off.

    Off, the heightmap gets no road bed (#317), so no ditches (#332, #337)
    and no pipes under their entrances (#334) either: they are cut into the
    bed and have nothing to belong to without it.
    """
    features = options.get("features") if isinstance(options, dict) else None
    if not isinstance(features, dict):
        return True
    return features.get("road_flatten", True) is not False


def rail_track_requested(options) -> bool:
    """Does the run lay Rail Enfusion Redux track on the main lines (#355
    step 2)? Sent as ``options["features"]["rail_track"]``; missing counts as
    yes, only an explicit ``False`` turns it off. Off, the railways keep the
    base-game bed of step 1 and the project never depends on the mod. On, it
    depends on the mod only when a piece is written."""
    features = options.get("features") if isinstance(options, dict) else None
    if not isinstance(features, dict):
        return True
    return features.get("rail_track", True) is not False


def power_lines_requested(options) -> bool:
    """Does the run build the power lines (#361, "Power lines (base
    game)")? Sent as ``options["features"]["power_lines"]``; missing counts
    as yes, only an explicit ``False`` turns it off. Off, the lines are
    still fetched (one merged query whatever the toggles say) but nothing
    is placed and no forest is cut."""
    features = options.get("features") if isinstance(options, dict) else None
    if not isinstance(features, dict):
        return True
    return features.get("power_lines", True) is not False


def rock_groups_requested(options) -> bool:
    """Forest decoration phase 3: rock groups round boulders and by rule,
    and springs. Sent as ``options["features"]["rock_groups"]``; missing
    counts as yes, only an explicit ``False`` turns it off."""
    features = options.get("features") if isinstance(options, dict) else None
    if not isinstance(features, dict):
        return True
    return features.get("rock_groups", True) is not False


def merge_lm_springs(landmarks: Optional[dict], lonlat: list, near_m: float = 30.0) -> tuple[dict, int]:
    """``(collection, added)``: the OSM landmark points plus a
    ``natural=spring`` point for each Lantmäteriet spring (lon, lat) that
    has no OSM spring within ``near_m``."""
    import math as _m

    features = list((landmarks or {}).get("features") or [])
    osm = [f["geometry"]["coordinates"][:2] for f in features
           if (f.get("properties") or {}).get("natural") == "spring"
           and (f.get("geometry") or {}).get("type") == "Point"]
    added = 0
    for lon, lat in lonlat:
        k = _m.cos(_m.radians(lat)) * 111_320.0
        if any(_m.hypot((lon - a) * k, (lat - b) * 110_540.0) < near_m for a, b in osm):
            continue
        ident = (int(round(lon * 1e6)) * 1_000_003 + int(round(lat * 1e6))) & 0x7FFFFFFF
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {"natural": "spring", "osm_id": ident, "osm_type": "lantmateriet",
                           "source": "lantmateriet"},
        })
        added += 1
    return {**(landmarks or {"type": "FeatureCollection"}), "features": features}, added


def note_lm_points(job, result, what: str = "springs") -> Optional[dict]:
    """Log what the Lantmäteriet point source gave (phase 3 springs, #629
    masts) and return its metadata block; None outside Sweden."""
    if result.status == "not_sweden":
        return None
    label = what.capitalize()
    if result.status == "ok":
        job.add_log(
            f"{label} (Lantmäteriet {result.product}): {len(result.points)} on this map", "info",
        )
    elif result.status == "unreadable":
        job.add_log(f"{label} (Lantmäteriet): the file could not be read; OSM {what} only",
                    "warning")
    elif result.tried:
        job.add_log(f"{label} (Lantmäteriet): not used ("
                    + ", ".join(f"{p}: {s}" for p, s in result.tried) + f"); OSM {what} only")
    return result.summary()


def merge_lm_masts(landmarks: Optional[dict], lonlat: list, heights: Optional[list] = None,
                   near_m: Optional[float] = None) -> tuple[dict, int]:
    """#629: ``(collection, added)``: the OSM landmark points plus a
    ``man_made=mast`` point for each Lantmäteriet mast (lon, lat) that has no
    OSM mast or communication tower within ``near_m`` (the same mast, mapped
    twice). ``heights`` (one per mast, metres) becomes the ``height`` tag
    only when it is above zero: an unknown height stays unknown and
    services.landmarks picks its default tower."""
    import math as _m

    from config.user_geodata import LM_MAST_SAME_AS_OSM_M
    from services.landmarks import landmark_kind

    near = LM_MAST_SAME_AS_OSM_M if near_m is None else near_m
    features = list((landmarks or {}).get("features") or [])
    osm = [f["geometry"]["coordinates"][:2] for f in features
           if (f.get("geometry") or {}).get("type") == "Point"
           and landmark_kind(f.get("properties") or {})[0] == "tower"]
    added = 0
    for i, (lon, lat) in enumerate(lonlat):
        k = _m.cos(_m.radians(lat)) * 111_320.0
        if any(_m.hypot((lon - a) * k, (lat - b) * 110_540.0) < near for a, b in osm):
            continue
        ident = (int(round(lon * 1e6)) * 1_000_003 + int(round(lat * 1e6))) & 0x7FFFFFFF
        props = {"man_made": "mast", "osm_id": ident, "osm_type": "lantmateriet",
                 "source": "lantmateriet"}
        height = heights[i] if heights and i < len(heights) else None
        try:
            height = float(height) if height is not None else None
        except (TypeError, ValueError):
            height = None
        if height is not None and _m.isfinite(height) and height > 0:
            props["height"] = f"{height:g}"
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": props,
        })
        added += 1
    return {**(landmarks or {"type": "FeatureCollection"}), "features": features}, added


async def step_lm_masts(landmarks: Optional[dict], country_codes, transformer,
                        job) -> tuple[Optional[dict], Optional[dict]]:
    """#629: ``(landmark points, metadata block)``: Lantmäteriet's masts
    (Topografi 50, the operator's file, config.user_geodata) joined to the
    OSM landmark points. Sweden only; the block is None elsewhere. A missing
    file is a run without them, an unreadable one a degraded run (the #422
    rule): never an error."""
    from services.user_geodata import load_points, points_to_lonlat, sweref_box

    codes = list(country_codes or [])
    result = await asyncio.to_thread(
        load_points, "mast", codes, sweref_box(transformer) if "SE" in codes else None,
    )
    meta = note_lm_points(job, result, "masts")
    if result.status == "unreadable":
        from services.degraded_run import mark

        mark(job, "lm_masts_unreadable")
    if meta is not None and result.status == "ok":
        meta["added"] = 0
        if result.points:
            landmarks, meta["added"] = merge_lm_masts(
                landmarks, points_to_lonlat(result.points), result.values)
    return landmarks, meta


async def step_lm_bar_gates(country_codes, transformer, job) -> tuple[list, Optional[dict]]:
    """#765: ``(points, summary)``: Lantmäteriet's road barriers (Topografi
    50, the operator's file) as ``(lon, lat, rotation)``. Sweden only; the
    summary is None elsewhere. The same rules as the masts: a missing file is
    a run on OSM alone, an unreadable one a degraded run, never an error."""
    from config.bar_gates import BAR_GATE_SOURCE
    from services.user_geodata import load_points, points_to_lonlat, sweref_box

    codes = list(country_codes or [])
    result = await asyncio.to_thread(
        load_points, BAR_GATE_SOURCE, codes, sweref_box(transformer) if "SE" in codes else None,
    )
    summary = note_lm_points(job, result, "road barriers")
    if result.status == "unreadable":
        from services.degraded_run import mark

        mark(job, "lm_bar_gates_unreadable")
    return [(lon, lat, rotation) for (lon, lat), rotation
            in zip(points_to_lonlat(result.points), result.values)], summary


def bar_gates_log(block: Optional[dict]) -> Optional[tuple[str, str]]:
    """#765: the job-log line for the bar gates, or None."""
    if not block:
        return None
    if block.get("failed"):
        return ("Bar gates: planning failed; none was placed", "warning")
    if not block.get("mapped"):
        return None
    by = block["by_source"]
    left = ", ".join(f"{k.replace('_', ' ')} {n}" for k, n in sorted(block["left_out"].items()))
    return (f"Bar gates: {block['placed']} across the road at a mapped barrier "
            f"({by['national']} from the national source, {by['osm']} from OSM)"
            + (f"; left out: {left}" if left else ""), "success" if block["placed"] else "info")


def edge_barriers_requested(options) -> bool:
    """#893: cliffs across the roads that leave the map. Sent as
    ``options["features"]["edge_barriers"]``; missing counts as yes, only an
    explicit ``False`` turns it off."""
    features = options.get("features") if isinstance(options, dict) else None
    if not isinstance(features, dict):
        return True
    return features.get("edge_barriers", True) is not False


def edge_barriers_log(block: Optional[dict]) -> Optional[tuple[str, str]]:
    """#893: the job-log line for the map-edge barriers, or None."""
    if not block:
        return None
    if block.get("failed"):
        return ("Map-edge barriers: planning failed; none was placed", "warning")
    left = ", ".join(f"{k.replace('_', ' ')} {n}" for k, n in sorted((block.get("left_out") or {}).items()))
    if not block.get("pieces"):
        return (f"Map-edge barriers: none placed (left out: {left})", "info") if left else None
    return (f"Map-edge barriers: {block['pieces']} granite cliff(s) in {block['runs']} run(s) across "
            f"{block['roads']} road(s) that leave the map"
            + (f" ({block['at_road_end']} at a road that stops short of the edge)"
               if block.get("at_road_end") else "")
            + (f"; {block['kept_on_the_road']} stand in water or against a building, kept because "
               "they are on the road" if block.get("kept_on_the_road") else "")
            + (f"; left out: {left}" if left else ""), "success")


def forest_decor_requested(options) -> bool:
    """Does the run dress the forests with dead wood and understory (forest
    decoration plan, phase 1)? Sent as ``options["features"]["forest_decor"]``;
    missing counts as yes, only an explicit ``False`` turns it off."""
    features = options.get("features") if isinstance(options, dict) else None
    if not isinstance(features, dict):
        return True
    return features.get("forest_decor", True) is not False


def forest_furniture_requested(options) -> bool:
    """Does the run place the forest furniture (deer stands, feed racks,
    anthills, bark-beetle traps, timber stacks; forest decoration phase 2)?
    Sent as ``options["features"]["forest_furniture"]``; missing counts as
    yes, only an explicit ``False`` turns it off."""
    features = options.get("features") if isinstance(options, dict) else None
    if not isinstance(features, dict):
        return True
    return features.get("forest_furniture", True) is not False


def forest_furniture_log(block: dict) -> str:
    """The activity-log line for the forest furniture, or "" when none."""
    placed = {k: v for k, v in (block.get("placed") or {}).items() if v}
    if not placed:
        return ""
    names = {"deer_stand": "deer stand(s)", "feed_rack": "feed rack(s)",
             "anthill": "anthill(s)", "beetle_trap": "bark-beetle trap(s)",
             "timber_stack": "timber stack(s)"}
    return "Forest furniture: " + ", ".join(
        f"{v} {names.get(k, k)}" for k, v in placed.items())


def power_feeders_requested(options) -> bool:
    """Did the user tick "Low-voltage feeders to villages" (#369)? Sent as
    ``options["features"]["power_feeders"]``; off unless sent as true (owner
    decision D5: the feeders are invented, so never by default), and only
    with the power lines on."""
    features = (options or {}).get("features") if isinstance(options, dict) else None
    if not isinstance(features, dict):
        return False
    return features.get("power_feeders") is True and power_lines_requested(options)


def ruins_only_requested(options) -> bool:
    """Did the user tick "Ruins only" (#883)? Sent as
    ``options["features"]["ruins_only"]``; off unless sent as true (the
    owner, 2026-12-29: off by default). The buildings are then written as
    their ruins (``config.building_ruins``)."""
    features = (options or {}).get("features") if isinstance(options, dict) else None
    if not isinstance(features, dict):
        return False
    return features.get("ruins_only") is True


def building_ruins_log(block: dict) -> str:
    """The activity-log line for a "Ruins only" map, or "" when it is off."""
    if not block.get("enabled"):
        return ""
    line = f"Ruins only: {block.get('ruins', 0)} building(s) written as ruins"
    if block.get("stand_ins"):
        line += f", {block['stand_ins']} of them the ruin of another model (theirs has none)"
    if block.get("kept"):
        line += f"; {block['kept']} left standing (no ruin fits)"
    return line


def powerlines_block(osm_data: dict, job, enfusion_gen=None) -> dict:
    """The ``powerlines`` block of the metadata and the import manifest
    (#361). ``{"detected": false, "fetched": true}`` states a map without
    lines; ``fetched: false`` that the data was never had (the query
    failed), which is not the same as none."""
    fetched = "power" not in (getattr(job, "osm_unfetched", None) or set())
    power = osm_data.get("power") or {}
    # The category also holds substations and transformers (#369): only the
    # lines say whether the map has power lines.
    lines = [f for f in power.get("features") or []
             if (f.get("geometry") or {}).get("type") == "LineString"]
    # ``ways`` counts OSM's; a national line (#370) makes the map detected too.
    ways = sum(1 for f in lines if not (f.get("properties") or {}).get("national_source"))
    block = {"detected": bool(lines), "fetched": fetched, "source": "osm"}
    # #370: per source, whether it was had (OSM, and each national one).
    sources = {"osm": {"fetched": fetched}}
    sources.update(getattr(job, "power_sources", None) or {})
    block["sources"] = sources
    if not lines:
        return block
    requested = power_lines_requested(getattr(job, "options", None))
    block["ways"] = ways
    block["option"] = "on" if requested else "off"
    if requested and enfusion_gen is not None:
        block.update(enfusion_gen.power_lines_block())
    return block


def barriers_block(osm_data: dict, enfusion_gen) -> dict:
    """#389: the ``barriers`` block of the metadata and the manifest.
    ``{"detected": false}`` on a map without a mapped fence, wall,
    retaining wall or guard rail, and no dual carriageway to rail (#467)."""
    feats = (osm_data.get("barriers") or {}).get("features") or []
    ways = sum(1 for f in feats if (f.get("properties") or {}).get("type") != "opening")
    laid = enfusion_gen.barriers_block()
    rails = laid.get("carriageway_rails") or {}
    # #466: the fences round house plots are laid with no OSM way; #467:
    # nor are the rails along the dual carriageways.
    if not ways and not laid.get("runs") and not rails.get("failed"):
        return {"detected": False}
    return {"detected": True, "ways": ways, **laid}


def road_tags_by_way(road_features: Optional[dict]) -> dict:
    """#467: ``{osm way id: {"oneway", "lit", "motorroad", "ref"}}`` from
    the OSM road features, for the tags the road classifier does not carry
    (#590: ``motorroad`` and ``ref`` for the edge posts)."""
    out: dict = {}
    for f in (road_features or {}).get("features") or []:
        props = f.get("properties") or {}
        way = props.get("osm_id")
        if way is None:
            continue
        tags = {k: str(props.get(k) or "") for k in ("oneway", "lit", "motorroad", "ref")
                if props.get(k)}
        if tags:
            out[way] = tags
    return out


def carriageway_rails_log(block: dict) -> Optional[tuple[str, str]]:
    """#467: the job-log line for the guard rails along the dual
    carriageways, or None when there is none."""
    rails = (block or {}).get("carriageway_rails") or {}
    if rails.get("failed"):
        return ("Guard rails: planning the rails along the dual carriageways failed; "
                "none was laid", "warning")
    if not rails.get("runs"):
        return None
    return (f"Guard rails: {rails['length_m']:g} m along the outer edges of "
            f"{rails['carriageways']} dual-carriageway way(s), {rails['pieces']} pieces on "
            f"{rails['runs']} line(s); gaps at junctions and slip roads and at "
            f"{rails.get('cut_by_decks', 0)} bridge(s)", "success")


def lights_log(block: dict) -> Optional[tuple[str, str]]:
    """#467: the job-log line for the street and yard lights, or None."""
    if (block or {}).get("failed"):
        return ("Street lights: planning failed; no lamp was placed", "warning")
    if not (block or {}).get("lamps"):
        return None
    stats = block.get("stats") or {}
    return (f"Street lights: {block['street_lamps']} lamp(s) along "
            f"{stats.get('roads_lit', 0)} street(s) with houses "
            f"({stats.get('lit_m', 0) / 1000:.1f} km lit), and {block['yard_lamps']} yard "
            f"light(s) on {stats.get('farms_lit', 0)} farm(s)", "success")


def delineators_log(block: dict) -> Optional[tuple[str, str]]:
    """#590: the job-log line for the white edge posts, or None."""
    if (block or {}).get("failed"):
        return ("Edge posts: planning failed; no post was placed", "warning")
    if not (block or {}).get("posts"):
        return None
    stats = block.get("stats") or {}
    km = stats.get("lined_m", 0) / 1000
    per_km = block["posts"] / km if km else 0.0
    by = stats.get("skipped_by") or {}
    numbered = stats.get("by_number", 0)
    why = ", ".join(f"{k} {v}" for k, v in sorted(by.items(), key=lambda kv: -kv[1]))
    return (f"Edge posts: {block['posts']} white post(s) along {stats.get('roads', 0)} "
            f"motorway/trunk/primary"
            + (f" and {numbered} numbered" if numbered else "")
            + f" way(s) ({km:.1f} km, {per_km:.0f} per km); "
            f"{stats.get('skipped', 0)} left out at junctions, bridges, rails and lamps"
            + (f" ({why})" if why else ""),
            "success")


def barriers_log(block: dict) -> Optional[tuple[str, str]]:
    """The job-log line for the barriers block, or None."""
    if not block.get("detected"):
        return None
    if block.get("failed"):
        return ("Barriers: planning the fences and walls failed; none was laid", "warning")
    stats = block.get("stats") or {}
    if not block.get("pieces"):
        return (f"Barriers: {block['ways']} OSM barrier way(s), none on the terrain clear of "
                "roads and buildings", "warning")
    kinds = ", ".join(
        f"{v['length_m']:g} m {k.replace('_', ' ')}" for k, v in sorted((stats.get("by_kind") or {}).items())
    )
    return (f"Barriers: {block['pieces']} wall pieces on {block['runs']} line(s) ({kinds}); "
            f"{stats.get('guard_rails_pushed', 0)} guard rail(s) moved to the road edge", "success")


def power_lines_log(block: dict) -> tuple[Optional[str], Optional[str]]:
    """``(success line, warning line)`` for the job log (#361)."""
    if not block.get("detected") or block.get("option") != "on":
        return None, None
    if block.get("failed"):
        return None, "Power lines: planning failed; no pole was placed (see the server log)"
    poles = (block.get("poles") or {}).get("placed", 0)
    if not poles:
        return None, ("Power lines: OpenStreetMap has lines here, but none lies on the "
                      "terrain, so none was placed")
    lines = block.get("lines") or {}
    km = sum(float(lines.get(k) or 0) for k in ("transmission_km", "distribution_km", "lv_km"))
    wires = block.get("wires") or {}
    ok = (f"Power lines: {poles} poles (base game), {km:.1f} km of line, "
          f"{wires.get('spans', 0)} wire spans; {block.get('corridor_ha', 0)} ha "
          "of forest corridor kept clear")
    gaps = block.get("gaps") or {}
    parts = []
    if gaps.get("water"):
        parts.append(f"{gaps['water']} break(s) over water")
    if gaps.get("ground_clearance"):
        parts.append(f"{gaps['ground_clearance']} span(s) low over the ground")
    if gaps.get("too_long"):
        parts.append(f"{gaps['too_long']} span(s) too long for one wire")
    kept = (block.get("poles") or {}).get("blocked_kept", 0)
    if kept:
        parts.append(f"{kept} pole(s) left on a road, railway or building")
    warn = ("Power lines: " + "; ".join(parts) + " (see import_manifest.json)") if parts else None
    return ok, warn


class JobCancelled(BaseException):
    """
    The owner stopped the job (#645).

    A BaseException, so that no ``except Exception`` fallback in the pipeline
    turns a stop into a degraded run or a failure.
    """


class MapGenerationJob:
    """Represents a map generation job with progress tracking."""

    def __init__(
        self, job_id: str, polygon_coords: list, options: dict, session_id: str
    ):
        self.job_id = job_id
        self.polygon_coords = polygon_coords
        self.options = _without_retired_options(options)
        self.session_id = session_id  # Owner session for access control
        self.status = "pending"
        # #645: set by the owner's Stop button. The pipeline looks at it at
        # every step boundary; the status stays "running" until the step in
        # progress has returned, so the output sweep leaves the folder alone.
        self.cancel_requested = False
        # Called once, when the job has actually reached "cancelled" (never
        # if it ends completed or failed instead): hands the rate-limit slot
        # back. Set by request_cancel.
        self.on_cancelled: Optional[Callable[[], None]] = None
        # #731: when the browser last asked for this job's status. A job
        # waiting in the generation queue that nobody asks about leaves it.
        self.last_seen = time.monotonic()
        # #731: what the job is waiting for before it can go on, if anything:
        # {"reason": "queue"} for its turn, {"reason": "memory"} for room
        # beside the other running maps (#687). Shown to the user as one
        # wait state; neither wait counts as a pipeline step or against the
        # job's timeout.
        self.wait: Optional[dict] = None
        # Taken out of the queue because no page asked for it any more.
        self.abandoned = False
        self._wait_started: Optional[float] = None
        # The running job's asyncio.timeout, set by run_generation, so a wait
        # can push the deadline back by as long as it took.
        self._deadline = None
        self._progress = 0
        # Phase timing. Assigning to `current_step` closes the previous phase
        # and opens a new one, so every step boundary in run_generation is
        # measured without the orchestrator having to say so.
        self._current_step = ""
        self._phase_name: Optional[str] = None
        self._phase_start = time.perf_counter()
        self.step_timings: list[dict] = []
        # #739: the job's wall-clock limit (run_generation's asyncio.timeout,
        # lengthened by _lengthen_timeout on a large map).
        self.timeout_minutes = JOB_TIMEOUT_MINUTES
        # #739: memory peaks between progress moves (see _trace_memory).
        self.memory_trace: list[dict] = []
        self.steps_completed = []
        self.logs = []  # Activity log messages for frontend display
        self.errors = []
        self.result = None
        self.created_at = datetime.utcnow().isoformat()
        self.completed_at = None
        # Per-feature-category data source, populated by step_fetch_features.
        # Maps "roads"/"buildings"/"water"/"forests"/"land_use" → display name
        # (e.g. "OpenStreetMap (Overpass)", "Lantmäteriet Hydrografi"). Surfaced
        # in metadata.json + the Data Sources appendix of SETUP_GUIDE.md.
        self.feature_sources: dict[str, str] = {}
        # Label of the Overpass mirror that actually served this job's data,
        # set by osm_service on the first successful query. Distinguishes the
        # local sidecar from a public mirror in the Activity Log and metadata.
        self.overpass_source: Optional[str] = None
        # What probe_overpass_mirrors returned for this job, set by
        # osm_service.probe_for_job: the local sidecar first, dead mirrors last.
        # Every later Overpass query of the job uses it too (#774). None: no
        # probe has run.
        self.overpass_endpoints: Optional[list] = None
        # A configured source that failed and fell back, or a feature
        # category that could not be downloaded at all (services.degraded_run).
        # The job still completes, but must not look like a clean success.
        self.degradations: list[dict] = []
        # #361: OSM categories whose query failed (not: came back empty).
        self.osm_unfetched: set[str] = set()
        # #394 C2: Jordbruksverket's field counts and unknown crop codes,
        # for metadata.json; None on a map with no fields fetched.
        self.fields_summary: Optional[dict] = None
        # #394 G5: what ESA WorldCover added in the OSM gaps, per class.
        self.worldcover_summary: Optional[dict] = None
        # #570: bridges on OSM ways the road query does not build, set by
        # osm_service.note_unlisted_bridges; None until a road query lands.
        self.unlisted_bridges: Optional[dict] = None

    @property
    def progress(self) -> int:
        return self._progress

    @progress.setter
    def progress(self, value: int) -> None:
        # #653: the long steps move the bar between their own phases (the
        # heightmap's resampling, road bed, water levelling; the masks'
        # rasterizing, soft edges, normalizing; the export), so every move
        # is a place to stop too, also inside a step run in a worker thread:
        # the JobCancelled ends that thread's call, and the pipeline unwinds
        # from its await. A stop request runs on the event loop, so it cannot
        # land between the pipeline's last check and its "completed".
        self.raise_if_cancelled()
        if value != self._progress:
            self._trace_memory(value)
        self._progress = value

    def _trace_memory(self, progress: int) -> None:
        """#739: the memory peak between two progress moves, kept for diagnosis."""
        peak = memory_probe.take_peak_bytes("trace")
        if peak is None:
            return
        last = self.logs[-1]["message"][:80] if self.logs else ""
        self.memory_trace.append({
            "progress": self._progress, "to": progress,
            "peak_mb": round(peak / 1024 ** 2), "after": last,
        })

    @property
    def current_step(self) -> str:
        return self._current_step

    @current_step.setter
    def current_step(self, value: str) -> None:
        # Every step boundary of the pipeline is a place to stop (#645).
        self.raise_if_cancelled()
        now = time.perf_counter()
        if value != self._phase_name:
            if self._phase_name:
                self.step_timings.append(self._timing_entry(now - self._phase_start))
            else:
                memory_probe.take_peak_bytes()
            self._phase_name = value
            self._phase_start = now
        self._current_step = value
        # #687: the step a restart would cut it off at (a no-op unless the
        # job is running under run_generation).
        from services import job_markers
        job_markers.note_step(self.job_id, value, self.progress)

    def begin_wait(self, reason: str, text: str) -> None:
        """
        Start a wait (#731): the queue, or memory (#687). The text is shown
        without opening a timing phase: a wait is not a pipeline step, and
        must not show up among the slowest steps.
        """
        if self.wait is None:
            self._wait_started = time.monotonic()
        self.wait = {"reason": reason}
        self._current_step = text

    def end_wait(self) -> float:
        """
        End the wait and give its time back: to the phase it interrupted and
        to the job's timeout. Returns the seconds waited.
        """
        if self.wait is None or self._wait_started is None:
            return 0.0
        waited = time.monotonic() - self._wait_started
        self.wait = None
        self._wait_started = None
        self._phase_start += waited
        deadline = self._deadline
        if deadline is not None and deadline.when() is not None:
            deadline.reschedule(deadline.when() + waited)
        return waited

    def touch(self) -> None:
        """The browser asked for this job's status (#731)."""
        self.last_seen = time.monotonic()

    def raise_if_cancelled(self) -> None:
        """Raise JobCancelled if a stop was requested and the job still runs."""
        if self.cancel_requested and self.status in ("pending", "running"):
            raise JobCancelled()

    def close_timing(self) -> None:
        """Close the phase that is still open, so the last step is measured."""
        if self._phase_name:
            self.step_timings.append(
                self._timing_entry(time.perf_counter() - self._phase_start))
            self._phase_name = None

    def _timing_entry(self, seconds: float) -> dict:
        """One closed phase: its time and (#739) the process's memory peak in it."""
        entry = {"step": self._phase_name, "seconds": round(seconds, 2)}
        peak = memory_probe.take_peak_bytes()
        if peak is not None:
            entry["peak_mb"] = round(peak / 1024 ** 2)
        return entry

    def memory_summary(self, top: int = 4) -> str:
        """`step: 3.2 GB` for the phases with the highest memory peak (#739)."""
        ranked = sorted(
            (s for s in self.step_timings if "peak_mb" in s),
            key=lambda s: s["peak_mb"], reverse=True,
        )[:top]
        return ", ".join(
            f"{s['step'].rstrip('.!').rstrip()} {s['peak_mb'] / 1024:.1f} GB"
            for s in ranked
        )

    def timing_summary(self, top: int = 5) -> str:
        """`step: 12.3 s` for the slowest phases, longest first."""
        ranked = sorted(
            self.step_timings, key=lambda s: s["seconds"], reverse=True,
        )[:top]
        return ", ".join(
            f"{s['step'].rstrip('.!').rstrip()} {s['seconds']:.1f}s"
            for s in ranked
        )

    def add_log(self, message: str, level: str = "info"):
        """
        Add a log message to the activity log.

        Args:
            message: The log message
            level: Log level (info, success, warning, error)
        """
        self.logs.append({
            "timestamp": datetime.utcnow().isoformat(),
            "level": level,
            "message": message,
        })

    def to_dict(self) -> dict:
        # #731: where a pending job stands in the generation queue. None once
        # it has started (or before it has taken its place in line).
        from services.job_queue import get_job_queue

        wait = None if self.wait is None else dict(self.wait)
        if wait is not None and wait["reason"] == "queue":
            queue = get_job_queue()
            position = queue.position(self)
            if position is None:  # just admitted
                wait = None
            else:
                wait.update(
                    position=position,
                    waiting=queue.waiting_count(),
                    running=queue.running_count(),
                )
        return {
            "job_id": self.job_id,
            "status": self.status,
            "wait": wait,
            "cancel_requested": self.cancel_requested,
            "progress": self.progress,
            "current_step": self.current_step,
            "steps_completed": self.steps_completed,
            "step_timings": self.step_timings,
            "memory_trace": self.memory_trace,
            "logs": self.logs,
            "errors": self.errors,
            "result": self.result,
            "degraded": list(self.degradations),
            "created_at": self.created_at,
            "completed_at": self.completed_at,
        }


# Global job storage (in production, use Redis or a database)
_jobs: dict[str, MapGenerationJob] = {}
_jobs_lock = threading.RLock()

# Track active downloads to prevent cleanup during file access
_active_downloads: set[str] = set()
_downloads_lock = threading.RLock()


def get_job(job_id: str) -> Optional[MapGenerationJob]:
    """Get a job by ID (thread-safe)."""
    with _jobs_lock:
        return _jobs.get(job_id)


def create_job(
    polygon_coords: list, options: dict, session_id: str
) -> MapGenerationJob:
    """
    Create a new map generation job.

    Args:
        polygon_coords: List of [lng, lat] coordinates defining the area
        options: Generation options (feature toggles). Terrain grid size and
            grid cell size are derived from the selected area, not options.
        session_id: Session ID of the user creating the job

    Returns:
        The created MapGenerationJob
    """
    # Generate a cryptographically secure job ID
    job_id = secrets.token_urlsafe(JOB_ID_BYTES)
    job = MapGenerationJob(job_id, polygon_coords, options, session_id)

    with _jobs_lock:
        _jobs[job_id] = job

    logger.info(f"Created job {job_id[:8]}... for session {session_id[:8]}...")
    return job


# #653: how often a download waiting on the network looks for a stop.
STOP_POLL_SECONDS = 0.5


async def until_stopped(job: "MapGenerationJob", aw):
    """
    Await ``aw``, but give up on it within STOP_POLL_SECONDS of a stop (#653).

    For the downloads (elevation, features, satellite): their time goes in
    requests in flight, which no checkpoint between requests can cut short.
    On a stop the download is cancelled at its current ``await``, the way the
    job timeout cancels it, and JobCancelled is raised here. A worker thread
    the download was awaiting runs on to its end; what it writes after the
    stopped job's files are gone is removed by the periodic output sweep,
    the same as after a timeout. A JobCancelled raised inside ``aw`` itself
    comes through as it is.
    """
    task = asyncio.ensure_future(aw)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=STOP_POLL_SECONDS)
            if done:
                return task.result()
            if job.cancel_requested and job.status in ("pending", "running"):
                task.cancel()
                try:
                    await task
                except BaseException:  # noqa: BLE001 - it is being abandoned
                    pass
                raise JobCancelled()
    finally:
        # Cancelled from outside (the job timeout): take the download along.
        if not task.done():
            task.cancel()


def request_cancel(
    job: MapGenerationJob, on_cancelled: Optional[Callable[[], None]] = None,
) -> bool:
    """
    Ask a pending or running job to stop (#645).

    Only sets a flag. The pipeline stops at its next checkpoint: a step
    boundary, a move of the progress bar (also inside a step running in a
    worker thread), or, in a download, within STOP_POLL_SECONDS
    (``until_stopped``, #653). ``run_generation`` then removes the job's
    files. Nothing is killed.

    ``on_cancelled`` is called once when the job has reached "cancelled",
    and not at all if it ends completed or failed first. It is kept only
    from the call that makes the request.

    Returns True if this call made the request, False if the job had already
    ended or a stop was already requested.
    """
    with _jobs_lock:
        if job.cancel_requested or job.status not in ("pending", "running"):
            return False
        job.cancel_requested = True
        job.on_cancelled = on_cancelled
    job.add_log("Stop requested — stopping...", "warning")
    logger.info(f"Stop requested for job {job.job_id[:8]}...")
    return True


def cleanup_job_session(job_id: str) -> None:
    """
    Remove the session association from a job when the session expires.

    This prevents issues where a job references a non-existent session.
    The job itself remains accessible via its ID for the cleanup period.
    """
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job:
            logger.debug(f"Cleared session association for job {job_id[:8]}...")
            # Keep the job but clear the session reference
            job.session_id = None


def mark_download_active(job_id: str) -> None:
    """Mark a job as having an active download."""
    with _downloads_lock:
        _active_downloads.add(job_id)
        logger.debug(f"Marked job {job_id[:8]}... as downloading")


def mark_download_complete(job_id: str) -> None:
    """Mark a job download as complete."""
    with _downloads_lock:
        _active_downloads.discard(job_id)
        logger.debug(f"Marked job {job_id[:8]}... download complete")


def is_download_active(job_id: str) -> bool:
    """Check if a job has an active download."""
    with _downloads_lock:
        return job_id in _active_downloads


# ---------------------------------------------------------------------------
# Pipeline step functions (pure logic, no job state)
# ---------------------------------------------------------------------------

async def step_detect_countries(polygon_coords: list) -> dict:
    """Step 1: Detect which countries the polygon intersects."""
    from services.country_detector import detect_countries
    return await detect_countries(polygon_coords)


async def step_fetch_elevation(
    bbox: dict,
    primary_country: str,
    job: Optional[MapGenerationJob] = None,
    max_pixels: int | None = None,
    terrain: tuple | None = None,
) -> dict:
    """Step 2: Download elevation data from the best available source."""
    from services.elevation_service import fetch_elevation

    result = await fetch_elevation(
        bbox, primary_country, job, max_pixels=max_pixels, terrain=terrain)
    if not result["data"]:
        raise RuntimeError("Failed to fetch elevation data from any source")
    return result


def note_forest_trees(job, metadata: dict, summary: dict) -> None:
    """Record what the project generator planted (#308) and flag the job
    when it is not what a clean run gives.

    ``summary`` is ``EnfusionProjectGenerator.tree_summary()``. Two
    outcomes are degradations: the planting step did not run, and the map
    was over its tree budget so every forest was thinned. Both are raised
    after the metadata took its copy of the job's degradations, so that
    copy is refreshed here: SETUP_GUIDE.md is written from the metadata.
    """
    from services.degraded_run import mark

    metadata["forest_trees"] = dict(summary)
    if summary.get("not_planted_reason"):
        mark(job, "trees_not_planted")
    elif int(summary.get("forests_failed") or 0):
        mark(job, "trees_partly_planted", count=str(int(summary["forests_failed"])))
    # #754: a factor of 0.0 is the strongest thinning there is, not a missing
    # one. ``or 1.0`` read it as full density, so a map whose forests were
    # left with no room at all was reported clean.
    factor = summary.get("density_factor")
    factor = 1.0 if factor is None else float(factor)
    limit = f"{int(summary.get('max_objects') or 0):,}".replace(",", " ")
    if summary.get("not_planted_reason"):
        pass
    elif factor <= 0.0 and int(summary.get("forests_with_generator") or 0):
        mark(job, "trees_budget_spent", limit=limit)
    elif factor < 1.0:
        mark(job, "trees_thinned", share=f"{factor:.0%}", limit=limit)
    entries = getattr(job, "degradations", None)
    if isinstance(entries, list):
        metadata["degraded_run"] = list(entries)


def note_culverts(job, metadata: dict, summary: dict) -> None:
    """Record the pipes laid under the ditch entrances (#334) and under the
    roads over small streams (#336), and flag the job when placing them
    failed.

    Like ``note_forest_trees`` it refreshes the metadata's copy of the job's
    degradations, which SETUP_GUIDE.md is written from.
    """
    from services.degraded_run import mark

    if (not summary.get("entrances") and not summary.get("crossings")
            and not summary.get("field_ditch_crossings") and not summary.get("failed")):
        return
    metadata["culverts"] = dict(summary)
    if summary.get("failed"):
        mark(job, "culverts_unavailable")
    entries = getattr(job, "degradations", None)
    if isinstance(entries, list):
        metadata["degraded_run"] = list(entries)


def note_bridges(job, metadata: dict, summary: dict) -> None:
    """Record the concrete decks laid over the bridge ways (#375), log
    them, and flag the job when placing them failed. A map without a bridge
    way records nothing."""
    from config.bridges import BRIDGE_MAX_DECK_SLOPE_DEG
    from services.degraded_run import mark

    if not summary.get("bridge_ways") and not summary.get("failed"):
        return
    metadata["bridges"] = dict(summary)
    if summary.get("failed"):
        mark(job, "road_bridges_unavailable")
    elif job is not None:
        not_laid = (summary.get("off_terrain", 0) + summary.get("unseated", 0)
                    + summary.get("too_curved", 0) + summary.get("unconnected", 0)
                    + summary.get("footpaths", 0))
        job.add_log(
            f"Bridges: {summary['decks']} concrete deck(s), {summary['spans']} span(s) "
            f"and {summary['pillars']} pillar(s) over {summary['bridge_ways']} bridge "
            f"way(s) ({summary['shared_ways']} sharing a deck"
            + (f", {summary['lifted']} lifted up to {summary['max_lift_m']:g} m to clear "
               "what passes under" if summary.get("lifted") else "")
            + (f", {not_laid} not laid" if not_laid else "")
            + (f"; {summary['ends_off']} deck end(s) more than 0.35 m off the ground"
               + (f" ({summary.get('ends_off_water', 0)} over water, "
                  f"{summary.get('ends_off_no_road', 0)} with no road meeting them)"
                  if summary.get("ends_off_water") or summary.get("ends_off_no_road") else "")
               if summary.get("ends_off") else "")
            + (f"; {summary['ends_to_junction']} deck end(s) let down to the road their "
               "approach meets" if summary.get("ends_to_junction") else "")
            + (f"; {summary['carriageway_pairs']} crossing(s) with a deck per carriageway, "
               "set to one height" if summary.get("carriageway_pairs") else "")
            + (f"; {summary['slope_capped']} deck(s) raised at the lower end to the "
               f"{BRIDGE_MAX_DECK_SLOPE_DEG:g} degree cap" if summary.get("slope_capped") else "")
            + (f"; {summary['path_decks_over_cap']} footbridge deck(s) steeper than "
               f"{BRIDGE_MAX_DECK_SLOPE_DEG:g} degrees, left at their path's slope"
               if summary.get("path_decks_over_cap") else "")
            + (f"; ground cut under the decks on {summary['ground_cut_cells']} vertices, "
               f"up to {summary['max_ground_cut_m']:g} m" if summary.get("ground_cut_cells") else "")
            + ")",
            "success",
        )
        # #427: a deck that is still too steep, or a crossing whose
        # carriageways' decks are not level, is a defect: told as a warning.
        if summary.get("decks_too_steep"):
            job.add_log(
                f"Bridges: {summary['decks_too_steep']} road deck(s) steeper than "
                f"{BRIDGE_MAX_DECK_SLOPE_DEG:g} degrees (steepest "
                f"{summary.get('max_deck_slope_deg', 0):g}); check them in the roads layer",
                "warning",
            )
        if summary.get("pairs_unlevel"):
            job.add_log(
                f"Bridges: {summary['pairs_unlevel']} crossing(s) whose carriageways' decks "
                f"differ in height, by up to {summary.get('max_pair_step_m', 0):g} m",
                "warning",
            )
    entries = getattr(job, "degradations", None)
    if isinstance(entries, list):
        metadata["degraded_run"] = list(entries)


def note_elevation_fallback(job, elevation_result: dict) -> None:
    """Flag the job when the country's national elevation model did not serve it.

    A country with no national model in ELEVATION_CONFIGS is on 30 m data by
    design and stays a clean run; only a configured source that failed is a
    degradation.
    """
    from services.degraded_run import mark

    fallback = (elevation_result or {}).get("fallback_from")
    if not fallback:
        return
    source = fallback.get("source") or "The national elevation model"
    env_var = fallback.get("missing_credential")
    if env_var:
        mark(job, "elevation_no_credential", source=source, env_var=env_var)
    else:
        mark(job, "elevation_fallback", source=source)


async def step_fetch_osm(
    bbox: dict,
    output_dir: Path,
    job: Optional[MapGenerationJob] = None,
    country: Optional[str] = None,
) -> dict:
    """Step 3 (fallback): Fetch all features from OSM and save raw GeoJSON."""
    from services.osm_service import fetch_all_features
    from services.sites import merge_sites

    # #565: golf course parts, car parks and pitches join the land use (and
    # water hazards the water, cart paths the roads) as soon as they arrive.
    osm_data = _drop_empty_landmarks(_drop_empty_barriers(_drop_empty_power(_drop_empty_railways(
        merge_sites(await fetch_all_features(bbox, job, country))
    ))))

    # Tens of MB of GeoJSON on a large map: written off the event loop (#418).
    await asyncio.to_thread(_write_osm_geojson, osm_data, output_dir)

    if job is not None:
        osm_label = _osm_source_label(job)
        for category in osm_data:
            job.feature_sources[category] = osm_label

    return osm_data


def _write_osm_geojson(osm_data: dict, output_dir: Path) -> None:
    for name, data in osm_data.items():
        with open(output_dir / f"osm_{name}.geojson", "w") as f:
            json.dump(data, f)


def claim_landmark_buildings(osm_data: dict, job=None) -> None:
    """#567: mark the building outline that is a water tower, lighthouse,
    chimney, silo or tank (services.landmarks.claim_buildings); the
    generator places the object there instead of the building, or the
    building when the object is left out. Never fails the job."""
    if not (osm_data.get("landmarks") or {}).get("features"):
        return
    from services.landmarks import claim_buildings

    try:
        buildings, stats = claim_buildings(osm_data.get("landmarks"), osm_data.get("buildings"))
    except Exception:  # noqa: BLE001 - a map with an extra house is still a map
        logger.warning("Landmark buildings were not matched", exc_info=True)
        return
    if buildings is not None:
        osm_data["buildings"] = buildings
    if job is not None and (stats["claimed"] or stats["inside_building"]):
        job.add_log(
            f"Landmarks: {stats['claimed']} building outline(s) are a tower, silo or tank "
            f"and get that prefab where it has room; {stats['inside_building']} stand in a larger building "
            "and are left out")
def military_log(block: dict) -> Optional[tuple[str, str]]:
    """One activity-log line for the military areas (plan 5 C), or None."""
    if block.get("failed"):
        return ("Military areas: planning failed; no fence, gate or bunker was placed", "warning")
    placed = block.get("placed") or {}
    if not block.get("bases") and not placed:
        return None
    detail = ", ".join(f"{name}: {n}" for name, n in sorted(placed.items()))
    return (
        f"Military areas: {block.get('bases', 0)} base(s), {block.get('fenced', 0)} fenced "
        f"({block.get('fence_runs', 0)} run(s) in barriers.layer)"
        + (f", {block['too_large_to_fence']} too large to fence (gate only)"
           if block.get("too_large_to_fence") else "")
        + (f"; military.layer: {detail}" if detail else ""),
        "success",
    )


def landmarks_block(job, enfusion_gen) -> dict:
    """The ``landmarks`` block of the metadata (#390): runway and taxiway
    ways built (and left out), and the masts, towers and boulders placed by
    prefab, with what was left out and why."""
    return {
        "aeroways": dict(getattr(job, "aeroway_stats", None) or {}),
        "placed": dict(getattr(enfusion_gen, "landmark_counts", None) or {}),
        "left_out": dict(getattr(enfusion_gen, "landmark_stats", None) or {}),
    }


def landmarks_log(block: dict) -> Optional[str]:
    """One activity-log line for the placed landmarks, or None."""
    placed = block.get("placed") or {}
    if not placed:
        return None
    total = sum(placed.values())
    detail = ", ".join(f"{name}: {n}" for name, n in sorted(placed.items()))
    left = sum((block.get("left_out") or {}).values())
    return (
        f"Masts, towers, bus stops and other landmarks: {total} placed ({detail})"
        + (f"; {left} left out" if left else "")
    )


def note_blockig(job, result) -> Optional[dict]:
    """Log what became of Lantmäteriet's Blockig mark file (#422) and return
    the metadata block, or None for a map outside Sweden (the file is not
    opened there, and nothing is said about it).

    The five cases: no folder or an empty one (one line), no such file or
    not the expected file (a warning naming the path), a file that cannot be
    read (a degraded run), not Sweden (silence), and read (with the number
    of polygons on this map, 0 included)."""
    from services.degraded_run import mark

    status = result.status
    if status == "not_sweden":
        return None
    if status == "off":
        job.add_log(
            "Block fields (Lantmäteriet Blockig mark): not used, no file in the "
            "user geodata folder (USER_GEODATA_DIR); stones follow the land classes"
        )
    elif status == "missing":
        job.add_log(
            f"Block fields (Lantmäteriet Blockig mark): looked for {result.looked_at} "
            "and found neither; stones follow the land classes",
            "warning",
        )
    elif status == "invalid":
        job.add_log(
            f"Block fields (Lantmäteriet Blockig mark): {result.looked_at} is not "
            "Topografi 50's mark file; stones follow the land classes",
            "warning",
        )
    elif status == "unreadable":
        mark(job, "blockig_unreadable")
        job.add_log(
            f"Block fields (Lantmäteriet Blockig mark): {result.looked_at} could not "
            "be read; stones follow the land classes",
            "warning",
        )
    else:
        n = len(result.polygons)
        job.add_log(
            f"Block fields (Lantmäteriet Blockig mark): {n} polygon(s) on this map "
            f"from {Path(result.source).name}"
            + (" (cache built from it now)" if result.cache_built else ""),
            "success" if n else "info",
        )
    return result.summary()


def note_stones(job, metadata: dict, summary: dict, blockig: Optional[dict]) -> None:
    """Record the stones written (#422) and flag the job when the step
    failed or the map was over its stone budget. Refreshes the metadata's
    copy of the degradations, like ``note_forest_trees``."""
    from services.degraded_run import mark

    block = dict(summary)
    if blockig is not None:
        block["blockig_mark"] = blockig
    metadata["stones"] = block
    if summary.get("failed"):
        mark(job, "stones_not_placed")
    elif summary.get("thinned"):
        mark(job, "stones_thinned",
             limit=f"{int(summary.get('max_objects') or 0):,}".replace(",", " "))
    entries = getattr(job, "degradations", None)
    if isinstance(entries, list):
        metadata["degraded_run"] = list(entries)


def _drop_empty_landmarks(osm_data: dict) -> dict:
    """#390: a map without runways, masts, towers or boulders is left
    exactly as it was: the empty ``aeroways`` and ``landmarks`` categories
    are dropped as soon as they are fetched (and ``places``, #490, and
    ``military``, plan 5 C, ``shops``, #578, and ``dams``, #605)."""
    for category in ("aeroways", "landmarks", "places", "military", "shops", "dams"):
        collection = osm_data.get(category)
        if collection is not None and not collection.get("features"):
            osm_data.pop(category)
    return osm_data


def _drop_empty_railways(osm_data: dict) -> dict:
    """#355: a map without rail is left exactly as it was, so an empty
    ``railways`` category is dropped as soon as it is fetched: no
    ``osm_railways.geojson``, no feature source, nothing downstream."""
    railways = osm_data.get("railways")
    if railways is not None and not railways.get("features"):
        osm_data.pop("railways")
    return osm_data


async def step_fetch_national_power(osm_data: dict, bbox: dict, countries, output_dir: Path, job=None) -> None:
    """#370: national power lines (NVE in Norway) added to ``osm_data["power"]``
    to fill OSM's gaps; the planner cuts them where OSM has a line. What each
    source gave is ``job.power_sources`` (the manifest's ``sources``). Never
    raises: a failed source is a warning and a degraded-run note."""
    from services.national_power import fetch_national_power

    feats, sources = await fetch_national_power(bbox, countries, job)
    if job is not None:
        job.power_sources = sources
    if not feats:
        return
    if job is not None and isinstance(getattr(job, "feature_sources", None), dict):
        names = {"nve": "NVE Nettanlegg (power lines)", "lantmateriet": "Lantmäteriet Topografi 50 (power lines)"}
        used = sorted({(f.get("properties") or {}).get("national_source") for f in feats} - {None})
        job.feature_sources["power_national"] = ", ".join(names.get(s, s) for s in used)
    power = osm_data.setdefault("power", {"type": "FeatureCollection", "features": []})
    power["features"] = list(power.get("features") or []) + feats
    try:
        with open(output_dir / "national_power.geojson", "w") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f)
    except OSError:
        logger.warning("Could not write national_power.geojson", exc_info=True)


async def step_merge_lm_trails(osm_data: dict, bbox: dict, countries, output_dir: Path, job=None) -> Optional[dict]:
    """#635: the paths and tractor roads of Lantmäteriet's Topografi 50 that
    OSM does not have join ``osm_data["roads"]`` as ``highway=path`` (rules:
    ``config.lm_trails``). The operator's file is read from the user geodata
    folder; without it nothing is added and nothing is said beyond one log
    line. Returns the metadata block (``roads.lantmateriet_trails``), None
    outside Sweden. Never raises: a file that cannot be read is a degraded
    run, a failure here a warning."""
    from services.degraded_run import mark
    from services.lm_trails import load_trails, merge_trails

    def log(text: str, level: str = "info") -> None:
        if job is not None:
            job.add_log(text, level)

    try:
        result = await asyncio.to_thread(load_trails, countries, bbox)
        if result.status == "not_sweden":
            return None
        if result.status == "off":
            log("Paths and tractor roads (Lantmäteriet Topografi 50): not used, no "
                "kommunikation_sverige file in the user geodata folder; OSM trails only")
        elif result.status == "missing":
            log(f"Paths and tractor roads (Lantmäteriet Topografi 50): looked for "
                f"{result.looked_at} and found neither; OSM trails only")
        elif result.status == "invalid":
            log(f"Paths and tractor roads (Lantmäteriet Topografi 50): {result.looked_at} "
                "is not Topografi 50's kommunikation file; OSM trails only", "warning")
        elif result.status == "unreadable":
            mark(job, "lm_trails_unreadable")
        block = await asyncio.to_thread(merge_trails, osm_data, result, bbox)
        features = block.pop("_features", None) or []
        if result.status == "ok":
            log(
                f"Paths and tractor roads (Lantmäteriet Topografi 50): "
                f"{block.get('length_m', 0.0) / 1000.0:.1f} km in {block.get('pieces', 0)} "
                f"piece(s) that OSM does not have, added as trails "
                f"({len(result.lines)} line(s) of the file on this map)"
            )
        if features:
            if job is not None and isinstance(getattr(job, "feature_sources", None), dict):
                job.feature_sources["trails_national"] = (
                    "Lantmäteriet Topografi 50 (paths, tractor roads)"
                )
            try:
                with open(output_dir / "lantmateriet_trails.geojson", "w") as f:
                    json.dump({"type": "FeatureCollection", "features": features}, f)
            except OSError:
                logger.warning("Could not write lantmateriet_trails.geojson", exc_info=True)
        return block
    except Exception:  # noqa: BLE001 - an optional source never costs the map
        logger.warning("Lantmäteriet trails could not be merged", exc_info=True)
        log("Paths and tractor roads (Lantmäteriet Topografi 50): could not be added; "
            "OSM trails only", "warning")
        return {"status": "failed", "used": False}


async def step_place_names(osm_data: dict, country: Optional[str], transformer, job=None):
    """#490: the place names for the map, as ``(places, block)``: the
    country's national gazetteer where one is integrated and answers
    (config.place_names.NATIONAL_PLACE_SOURCES), else OSM's ``places``.
    ``block`` is the metadata block (source, why a national source was not
    used). Never raises: no names is still a map."""
    from config.place_names import NATIONAL_PLACE_SOURCES, PLACE_SOURCE_ATTRIBUTION
    from services.national_place_names import fetch_national_places
    from services.place_names import places_from_osm

    block: dict = {}
    places = None
    if transformer is not None and (country or "").upper() in NATIONAL_PLACE_SOURCES:
        try:
            w, s_, e, n = transformer.wgs84_envelope_of_terrain()
            envelope = {"west": w, "south": s_, "east": e, "north": n}
        except Exception:  # noqa: BLE001 - the national source is skipped
            envelope = None
        if envelope is not None:
            places, source, status = await fetch_national_places(country, envelope, transformer)
            block["national_source"] = source
            block["national_status"] = status
            if places:
                block["source"] = source
    if not places:
        try:
            places = places_from_osm(osm_data.get("places"))
        except Exception:  # noqa: BLE001 - no names is still a map
            logger.warning("OSM place names could not be read", exc_info=True)
            places = []
        block["source"] = "osm"
    block["attribution"] = PLACE_SOURCE_ATTRIBUTION.get(block["source"], "")
    block["candidates"] = len(places)
    if job is not None and isinstance(getattr(job, "feature_sources", None), dict):
        labels = {"topografi50": "Lantmäteriet Topografi 50 (place names)",
                  "kartverket": "Kartverket Stedsnavn (place names)",
                  "nls": "NLS geographic names (place names)"}
        job.feature_sources["place_names"] = labels.get(
            block["source"], job.feature_sources.get("places") or "OpenStreetMap")
    if job is not None and block.get("national_source") and block["source"] == "osm":
        job.add_log(
            f"Place names: the national gazetteer ({block['national_source']}) gave none "
            f"({block.get('national_status')}); OpenStreetMap's names are used",
            "warning" if block.get("national_status") in ("failed", "unreadable") else "info",
        )
    return places, block


def place_names_log(block: dict) -> Optional[str]:
    """One activity-log line for the names placed, or None."""
    placed = block.get("placed") or {}
    total = sum(placed.values())
    if not total:
        return None
    names = {"osm": "OpenStreetMap", "topografi50": "Lantmäteriet Topografi 50",
             "kartverket": "Kartverket Stedsnavn", "nls": "NLS geographic names"}
    detail = ", ".join(f"{k}: {v}" for k, v in sorted(placed.items(), key=lambda kv: -kv[1]))
    return (f"✓ Place names: {total} on the map from "
            f"{names.get(block.get('source'), block.get('source'))} ({detail})")


def _drop_empty_power(osm_data: dict) -> dict:
    """#361: the same rule for power lines: none fetched, no
    ``osm_power.geojson`` and nothing downstream."""
    power = osm_data.get("power")
    if power is not None and not power.get("features"):
        osm_data.pop("power")
    return osm_data


def _drop_empty_barriers(osm_data: dict) -> dict:
    """#389: the same rule for fences, walls and guard rails."""
    barriers = osm_data.get("barriers")
    if barriers is not None and not barriers.get("features"):
        osm_data.pop("barriers")
    return osm_data


def _empty_fc() -> dict:
    """Return an empty GeoJSON FeatureCollection."""
    return {"type": "FeatureCollection", "features": []}


def _merge_feature_collections(fc1: dict, fc2: dict) -> dict:
    """Merge two GeoJSON FeatureCollections by concatenating features."""
    features = fc1.get("features", []) + fc2.get("features", [])
    return {"type": "FeatureCollection", "features": features}


def _overpass_endpoints(job: Optional[MapGenerationJob]) -> Optional[list]:
    """The mirror order the job's probe found, for the Overpass queries after
    the main one (#774); None without a probe."""
    return getattr(job, "overpass_endpoints", None)


def _osm_source_label(job: Optional[MapGenerationJob]) -> str:
    """Display name for the OSM source, naming the mirror that served it.

    The local sidecar and the public pool are both "OpenStreetMap", but which
    one answered is worth recording in metadata.json and the SETUP_GUIDE — it
    is the difference between reproducible local data and a volunteer mirror.
    """
    mirror = getattr(job, "overpass_source", None) if job else None
    if mirror == "Local Overpass":
        return "OpenStreetMap (local Overpass)"
    if mirror:
        return f"OpenStreetMap (Overpass, {mirror})"
    return "OpenStreetMap (Overpass)"


def _safe_result(result, name: str, job=None) -> dict:
    """Convert a fetch result to a safe FeatureCollection."""
    if isinstance(result, Exception):
        logger.error(f"Failed to fetch {name}: {result}")
        if job:
            job.add_log(f"Warning: Failed to fetch {name}: {result}", "warning")
        return _empty_fc()
    return result or _empty_fc()


async def step_fetch_features(
    bbox: dict,
    primary_country: str,
    output_dir: Path,
    job: Optional[MapGenerationJob] = None,
) -> dict:
    """
    Step 3: Fetch geographic features from the best available source.

    For Sweden (SE) with credentials: Lantmäteriet APIs (primary) + OSM (roads/buildings).
    For all other countries: OSM Overpass (all features).

    Returns the standard osm_data dict with keys:
        roads, water, forests, buildings, land_use
    """
    from config.lantmateriet import LANTMATERIET_CONFIG

    use_lantmateriet = (
        primary_country == "SE"
        and LANTMATERIET_CONFIG.has_credentials()
    )

    # #394 C2: Jordbruksverket's fields need no key, so every Swedish map
    # gets them, with or without Lantmäteriet; fetched alongside the rest.
    fields_task = None
    if primary_country == "SE":
        from services.jordbruksverket import fetch_sjv_fields
        fields_task = asyncio.ensure_future(fetch_sjv_fields(bbox, job))

    try:
        if use_lantmateriet:
            result = await _fetch_features_sweden(bbox, output_dir, job)
        else:
            result = await step_fetch_osm(bbox, output_dir, job, primary_country)
    except BaseException:
        if fields_task is not None:
            fields_task.cancel()
        raise

    if fields_task is not None:
        _attach_fields(result, await fields_task, output_dir, job)

    await _add_river_area_centrelines(result, bbox, output_dir, job)

    # #394 G5: outside the Nordics, ESA WorldCover fills the land cover where
    # OSM (any polygon) has none. After the OSM fetch, which it is cut against.
    from services.worldcover import applies_to
    if applies_to(primary_country):
        result = await _add_worldcover(result, bbox, output_dir, job)
    return result


async def _add_river_area_centrelines(result: dict, bbox: dict, output_dir: Path, job) -> None:
    """#602: a river drawn only as an area (Lantmäteriet Hydrografi's
    WatercoursePolygon, with no WatercourseLine through it) gets a centre
    line, so the heightmap carves it along a profile and it gets water.
    Never fails the job: a map without the line is the map as it was."""
    from services import river_area_centrelines

    water = result.get("water")
    if not (water or {}).get("features"):
        return
    box_deg = (bbox["west"], bbox["south"], bbox["east"], bbox["north"])
    stats = {"added": 0}
    try:
        stats = await asyncio.to_thread(
            river_area_centrelines.add_area_centrelines, water, box_deg,
        )
    except Exception:  # noqa: BLE001
        logger.warning("River area centre lines failed; areas keep no line", exc_info=True)
    # #623: a river area split where a bridge crosses it: the lines through
    # its two pieces are joined under the bridge, so the water runs under it.
    gaps = {"joined": 0}
    try:
        from services.river_area_bridge_gaps import join_area_gaps_under_bridges

        gaps = await asyncio.to_thread(
            join_area_gaps_under_bridges, water, result.get("roads"), box_deg,
        )
    except Exception:  # noqa: BLE001
        logger.warning("Joining river areas under bridges failed; pieces kept apart", exc_info=True)
    # #626: a tributary that ends at a river area's outline is carried on
    # to the line through the area (drawn above or mapped), as OSM joins them.
    joins = {"joined": 0}
    try:
        joins = await asyncio.to_thread(
            river_area_centrelines.join_tributaries_to_area_lines, water, box_deg,
        )
    except Exception:  # noqa: BLE001
        logger.warning("Joining tributaries to river areas failed", exc_info=True)
    if not stats["added"] and not joins["joined"] and not gaps["joined"]:
        return
    if job is not None and gaps["joined"]:
        job.add_log(
            f"Rivers: {gaps['joined']} river area(s) split at a bridge joined by a line under it "
            f"(gaps up to {gaps['max_gap_m']:g} m)"
        )
    if job is not None and stats["added"]:
        job.add_log(
            f"Rivers: {stats['added']} river area(s) with no line through them "
            f"got a centre line ({stats['km']:.1f} km)"
        )
    if job is not None and joins["joined"]:
        job.add_log(
            f"Rivers: {joins['joined']} stream end(s) at a river area joined to "
            f"the river's line"
        )
    with open(output_dir / "osm_water.geojson", "w") as f:
        json.dump(water, f)


async def _add_worldcover(result: dict, bbox: dict, output_dir: Path, job) -> dict:
    """``result`` with ESA WorldCover's land cover added in the OSM gaps (#394 G5).
    Unchanged when the read failed: the fetcher has marked the run degraded."""
    from config.worldcover import WORLDCOVER_SOURCE
    from services.worldcover import fetch_worldcover_fill, merge_fill

    fill = await fetch_worldcover_fill(bbox, result, job)
    if fill is None:
        return result
    features = [f for k in ("forests", "land_use", "water") for f in fill.get(k) or []]
    with open(output_dir / "osm_worldcover.geojson", "w") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)
    if job is not None:
        job.worldcover_summary = {"source": WORLDCOVER_SOURCE, "added_by_class": fill["counts"]}
        if isinstance(getattr(job, "feature_sources", None), dict) and features:
            job.feature_sources["land_cover_fill"] = WORLDCOVER_SOURCE
    return merge_fill(result, fill)


def _attach_fields(result: dict, sjv: Optional[dict], output_dir: Path, job) -> None:
    """Put Jordbruksverket's fields (#394 C2) into the feature dict as
    ``fields``, the collection the surface masks read. Nothing when the fetch
    failed: the fetcher has marked the run degraded and the map keeps the
    farmland Marktäcke or OSM mapped."""
    from services.jordbruksverket import field_features, fields_summary

    summary = fields_summary(sjv)
    if summary is None:
        return
    fields = field_features(sjv)
    fields.pop("summary", None)
    result["fields"] = fields
    with open(output_dir / "osm_fields.geojson", "w") as f:
        json.dump(fields, f)
    if job is not None:
        job.fields_summary = summary
        if isinstance(getattr(job, "feature_sources", None), dict):
            job.feature_sources["fields"] = "Jordbruksverket"


def _sweden_buildings(lm_buildings, osm_buildings, osm_label: str, job,
                      bbox: Optional[dict] = None) -> tuple[dict, str]:
    """``(buildings FeatureCollection, source label)`` for a Swedish map (#397).

    Lantmäteriet's buildings, with the OSM ones outside Sweden; when the LM
    fetch failed, OSM's, and the run is flagged.
    """
    from services.degraded_run import mark_if_requested

    if isinstance(lm_buildings, BaseException) or lm_buildings is None:
        from services.lantmateriet.byggnader_service import LantmaterietRefused
        refused = isinstance(lm_buildings, LantmaterietRefused)
        mark_if_requested(
            job, "buildings_lm_refused" if refused else "buildings_lm_unavailable", "buildings",
        )
        return (_safe_result(osm_buildings, "buildings", job),
                f"{osm_label} (Lantmäteriet Byggnader unavailable)")
    from services.country_detector import _detect_countries_polygon, country_geometry
    from services.lantmateriet.byggnader_service import merge_with_osm

    osm_fc = osm_buildings if isinstance(osm_buildings, dict) else None
    merged, stats = merge_with_osm(lm_buildings, osm_fc, country_geometry("SE"))
    # A failed OSM building query lost nothing on a map that is all Sweden:
    # its buildings came from Lantmäteriet. On a border map it still did.
    if bbox is not None and _detect_countries_polygon([
        [bbox["west"], bbox["south"]], [bbox["east"], bbox["south"]],
        [bbox["east"], bbox["north"]], [bbox["west"], bbox["north"]],
    ]) == ["SE"]:
        from services.degraded_run import unmark
        unmark(job, "buildings_unavailable")
    merged["lm_stats"] = stats
    if job is not None:
        job.add_log(
            f"Buildings: {stats['lm_buildings']} from Lantmäteriet Byggnader, "
            f"{stats['osm_replaced']} OSM building(s) replaced, "
            f"{stats['osm_kept_outside_sweden']} kept outside Sweden"
        )
        if stats["unknown_purposes"]:
            job.add_log(
                f"Buildings: {sum(stats['unknown_purposes'].values())} with a purpose "
                "this version does not know got the generic prefab",
                "warning",
            )
    label = "Lantmäteriet Byggnader"
    if stats["osm_kept_outside_sweden"]:
        label += f" + {osm_label} outside Sweden"
    return merged, label


async def _fetch_features_sweden(
    bbox: dict,
    output_dir: Path,
    job: Optional[MapGenerationJob] = None,
) -> dict:
    """
    Fetch features for Sweden using Lantmäteriet as primary + OSM for roads/buildings.

    Data source strategy:
    - Roads:     OSM (always — Lantmäteriet has no road data in these APIs)
    - Buildings: Lantmäteriet Byggnader (footprints + purpose, #397), OSM outside
                 Sweden on a border map → OSM fallback if it fails
    - Water:     Lantmäteriet Hydrografi (primary) + Marktäcke water (supplement)
                 → OSM fallback if both fail
    - Forests:   Lantmäteriet Marktäcke (primary) → OSM fallback if fails
    - Land use:  Lantmäteriet Marktäcke (primary) → OSM fallback if fails
    """
    from services.lantmateriet.hydrografi_service import fetch_lantmateriet_water
    from services.lantmateriet.marktacke_service import fetch_lantmateriet_land_cover
    from services.lantmateriet.byggnader_service import fetch_lm_buildings
    from services.osm_service import fetch_categories, probe_for_job

    bbox_tuple = (bbox["west"], bbox["south"], bbox["east"], bbox["north"])

    if job:
        job.add_log(
            "Sweden detected — using Lantmäteriet official data for water, "
            "land cover and buildings (OSM for roads)..."
        )
        job.progress = 27

    # Probe the Overpass mirror pool once; the ranked order is reused for the
    # OSM roads/buildings fetches and any land-cover fallbacks further down.
    overpass_endpoints = await probe_for_job(job, "SE")

    # Launch all fetches concurrently:
    # Lantmäteriet: water (Hydrografi) + land cover (Marktäcke)
    # OSM: roads + buildings (always needed)
    lm_water_task = fetch_lantmateriet_water(bbox_tuple, job)
    lm_land_cover_task = fetch_lantmateriet_land_cover(bbox_tuple, job)
    # Buildings (#397): Lantmäteriet Byggnader is the footprint source in
    # Sweden, with each building's registered purpose; OSM is the fallback.
    lm_buildings_task = fetch_lm_buildings(bbox_tuple, job)
    # Roads and buildings come back from a single merged Overpass query, so
    # this costs one query slot rather than two competing ones (issue #168).
    # Single trees, tree rows and hedges (#316) are OSM everywhere: Marktäcke
    # maps areas only.
    # Railways (#355), power lines (#361) and barriers (#389) are OSM
    # everywhere too.
    osm_task = fetch_categories(
        bbox, ["roads", "buildings", "trees", "railways", "power", "barriers", "aeroways",
               "landmarks", "places", "sites", "military", "shops", "dams"],
        job, overpass_endpoints,
    )

    lm_water, lm_land_cover, lm_buildings, osm_features = await asyncio.gather(
        lm_water_task,
        lm_land_cover_task,
        lm_buildings_task,
        osm_task,
        return_exceptions=True,
    )
    # #653: a stop raised in one branch comes back here as a result, which
    # the fallbacks below would take for a failed source.
    for _branch in (lm_water, lm_land_cover, lm_buildings, osm_features):
        if isinstance(_branch, JobCancelled):
            raise _branch

    if isinstance(osm_features, Exception):
        logger.error(f"OSM roads/buildings fetch failed: {osm_features}")
        from services.degraded_run import mark_category_unavailable
        mark_category_unavailable(job, "roads")
        # Buildings are only missing if Lantmäteriet failed too (below).
        if isinstance(lm_buildings, BaseException) or lm_buildings is None:
            mark_category_unavailable(job, "buildings")
        from services.osm_service import note_unfetched
        note_unfetched(job, "roads")
        for _category in ("trees", "railways", "power", "barriers", "aeroways", "landmarks",
                          "places", "sites", "military", "shops", "dams"):
            mark_category_unavailable(job, _category)
            note_unfetched(job, _category)
        osm_features = {}
    osm_roads = osm_features.get("roads")
    osm_buildings = osm_features.get("buildings")
    osm_trees = osm_features.get("trees")

    result = {}
    sources: dict[str, str] = {}
    osm_label = _osm_source_label(job)

    # --- Roads: always OSM ---
    result["roads"] = _safe_result(osm_roads, "roads", job)
    sources["roads"] = osm_label

    # --- Buildings: Lantmäteriet Byggnader primary, OSM fallback (#397) ---
    # The merge with OSM is a second of shapely work: off the loop (#418).
    result["buildings"], sources["buildings"] = await asyncio.to_thread(
        _sweden_buildings, lm_buildings, osm_buildings, osm_label, job, bbox,
    )

    # --- Single trees, tree rows, hedges: always OSM ---
    result["trees"] = _safe_result(osm_trees, "trees", job)
    sources["trees"] = osm_label

    # --- Railways (#355): OSM, and only when there are any ---
    osm_rail = osm_features.get("railways")
    if osm_rail and osm_rail.get("features"):
        result["railways"] = osm_rail
        sources["railways"] = osm_label

    # --- Power lines (#361): OSM, and only when there are any ---
    osm_power = osm_features.get("power")
    if osm_power and osm_power.get("features"):
        result["power"] = osm_power
        sources["power"] = osm_label

    # --- Barriers (#389): OSM, and only when there are any ---
    osm_barriers = osm_features.get("barriers")
    if osm_barriers and osm_barriers.get("features"):
        result["barriers"] = osm_barriers
        sources["barriers"] = osm_label
    # --- Runways, masts, towers, boulders (#390), place names (#490):
    # OSM, only when any ---
    for _category in ("aeroways", "landmarks", "places", "military", "shops", "dams"):
        _collection = osm_features.get(_category)
        if _collection and _collection.get("features"):
            result[_category] = _collection
            sources[_category] = osm_label

    # --- Water: Lantmäteriet Hydrografi primary, OSM fallback ---
    if isinstance(lm_water, Exception) or lm_water is None:
        if job:
            reason = str(lm_water) if isinstance(lm_water, Exception) else "no data"
            job.add_log(
                f"Lantmäteriet water unavailable ({reason}), "
                f"falling back to OpenStreetMap...",
                "warning",
            )
        osm_water = (
            await fetch_categories(bbox, ["water"], job, overpass_endpoints)
        ).get("water")
        result["water"] = _safe_result(osm_water, "water", job)
        sources["water"] = f"{osm_label} (Lantmäteriet Hydrografi unavailable)"
    else:
        result["water"] = lm_water
        sources["water"] = "Lantmäteriet Hydrografi"

    # --- Forests + Land use: Lantmäteriet Marktäcke primary, OSM fallback ---
    if isinstance(lm_land_cover, Exception) or lm_land_cover is None:
        if job:
            reason = str(lm_land_cover) if isinstance(lm_land_cover, Exception) else "no data"
            job.add_log(
                f"Lantmäteriet land cover unavailable ({reason}), "
                f"falling back to OpenStreetMap...",
                "warning",
            )
        osm_land = await fetch_categories(
            bbox, ["forests", "land_use"], job, overpass_endpoints
        )
        result["forests"] = _safe_result(osm_land.get("forests"), "forests", job)
        result["land_use"] = _safe_result(osm_land.get("land_use"), "land_use", job)
        sources["forests"] = f"{osm_label} (Lantmäteriet Marktäcke unavailable)"
        sources["land_use"] = sources["forests"]
    else:
        result["forests"] = lm_land_cover.get("forests", _empty_fc())
        result["land_use"] = lm_land_cover.get("land_use", _empty_fc())
        sources["forests"] = "Lantmäteriet Marktäcke"
        sources["land_use"] = "Lantmäteriet Marktäcke"

        # Merge Marktäcke supplementary water (Hav, Sjö, etc.) into water
        marktacke_water = lm_land_cover.get("water", {})
        if marktacke_water.get("features"):
            result["water"] = _merge_feature_collections(
                result["water"], marktacke_water
            )
            # If Hydrografi already gave us water, note the supplement.
            if sources["water"] == "Lantmäteriet Hydrografi":
                sources["water"] = "Lantmäteriet Hydrografi + Marktäcke"

    # --- Golf course parts, car parks, pitches (#565): OSM everywhere, merged
    # into the land use (Marktäcke has none of them), water and roads ---
    osm_sites = osm_features.get("sites")
    if osm_sites and osm_sites.get("features"):
        from services.sites import merge_sites

        before = len(result["land_use"].get("features") or [])
        result["sites"] = osm_sites
        merge_sites(result)
        if len(result["land_use"].get("features") or []) > before and "OpenStreetMap" not in sources["land_use"]:
            sources["land_use"] += f" + {osm_label} (golf, parking, sports grounds)"

    # Save GeoJSON files (same naming as OSM path for downstream compatibility),
    # off the event loop (#418).
    # #812: OSM's roofs are no buildings of this map, nor in its files; they
    # go with it to step_street_objects, which takes them out.
    osm_roofs = result["buildings"].pop("osm_roofs", None)
    await asyncio.to_thread(_write_osm_geojson, result, output_dir)
    if osm_roofs:
        result["buildings"]["osm_roofs"] = osm_roofs

    if job is not None:
        job.feature_sources = sources

    return result


def step_generate_heightmap(
    dem_bytes: bytes,
    osm_data: dict,
    target_size: int | tuple[int, int],
    target_resolution: float,
    output_dir: Path,
    job: Optional[MapGenerationJob] = None,
    transformer=None,
    building_features: Optional[dict] = None,
    road_flatten: bool = True,
    rail_track: bool = False,
    primary_country: str = "",
    object_packs: tuple[str, ...] = (),
) -> dict:
    """Step 4: Generate heightmap with road flattening and water leveling.

    On a map whose country has ditches (``FIELD_DITCH_COUNTRIES``) the crop
    fields that meet are kept apart by a ditch (#488), cut with the road bed.

    The railways of ``osm_data`` (#355) get a track bed on the same terms as
    the roads: none with ``road_flatten`` off.

    Args:
        target_size: Output heightmap dimensions.
            - int: square heightmap (size x size)
            - tuple (size_x, size_z): non-square heightmap (width x height)
        road_flatten: ``False`` leaves the ground under roads as the DEM has
            it (#324): the heightmap is made without the roads, so there is
            no road bed, no ditch and no ditch entrance.

    Returns result dict including '_elevation_array' and '_dem_metadata'
    for reuse in step 5 (avoids re-parsing the DEM).
    """
    from config.field_ditches import FIELD_DITCH_COUNTRIES
    from services.heightmap_generator import generate_heightmap

    if not road_flatten:
        logger.info("Road levelling is switched off: the ground under roads is left as it is")
        if job:
            job.add_log(
                "Flatten terrain along roads is off: the ground under roads is "
                "left as it is, with no ditches"
            )

    from services.heightmap_generator import ElevationTruncatedError

    try:
        result = generate_heightmap(
            dem_bytes=dem_bytes,
            road_features=osm_data.get("roads") if road_flatten else None,
            water_features=osm_data.get("water"),
            transformer=transformer,
            target_size=target_size,
            target_resolution_m=target_resolution,
            output_dir=output_dir,
            job=job,
            building_features=building_features,
            land_use_features=osm_data.get("land_use"),
            rail_features=_rail_bed_features(osm_data, rail_track) if road_flatten else None,
            field_features=osm_data.get("fields"),
            field_ditches=(primary_country or "").upper() in FIELD_DITCH_COUNTRIES,
            # #605: raised as embankments; with the water, whatever the roads.
            dam_features=osm_data.get("dams"),
            # #766: with the pack only; levelled with the roads.
            level_objects={
                "landmarks": osm_data.get("landmarks"), "object_packs": object_packs,
                "country": primary_country,
            } if object_packs and road_flatten else None,
        )
        # #622: the overlap pass's eviction list is for the heightmap step
        # only (it pops it); it must not reach features.json.
        if building_features is not None:
            building_features.pop("overlap_evicted", None)
        return result
    except ElevationTruncatedError:
        # The caller tries again on another DEM, with the same buildings.
        raise
    except BaseException:
        if building_features is not None:
            building_features.pop("overlap_evicted", None)
        raise


def _railways_block(osm_data, transformer, prep, heightmap_result) -> Optional[dict]:
    """The ``railways`` block of the metadata (#355), ``None`` without rail.
    Never fails the run: a block that cannot be made says so."""
    if prep is None or not (osm_data.get("railways") or {}).get("features"):
        return None
    try:
        from services.railways import crossing_points, summary

        return summary(
            osm_data["railways"], transformer,
            crossings=crossing_points(osm_data["railways"], osm_data.get("roads")),
            bed=heightmap_result.get("rail_bed"),
            buildings_dropped=prep.get("buildings_dropped", 0),
        )
    except Exception:  # noqa: BLE001 - a summary must not cost the map
        logger.warning("The railways summary could not be made", exc_info=True)
        return {"detected": True, "summary_failed": True}


def _rail_bed_features(osm_data: dict, track: bool = False) -> Optional[dict]:
    """The railway pieces that get a bed (#355), or ``None`` without rail.
    With ``track`` the main lines' bed is as wide as the track pieces."""
    if not (osm_data.get("railways") or {}).get("features"):
        return None
    from services.railways import bed_features

    return bed_features(osm_data["railways"], track=track)


def rail_track_gap_log(track: dict) -> str:
    """One log line naming every stretch the track left out and every
    piece not written (#355): a dropped piece is never silent. Empty when
    nothing was left out. Level crossings without road plates (#805) too."""
    reasons = {
        "off_ground": "piece(s) dropped: more than 1 m off the ground",
        "off_line": "stretch(es) where the pieces could not follow the line",
        "bridge_missed": "bridge(s) the spans could not cover",
        "crossing_missed": "level crossing(s) the crossing piece could not take",
        "tunnel": "tunnel piece(s) left out: less than 1 m of ground over them (the elevation model shows no hill there)",
        "double_track": "piece(s) of a second track dropped beside the first",
        # #360: every yard branch left without track, by why.
        "siding_not_off_main_line": "yard track(s) not leaving a main line (a yard ladder or loose track)",
        "siding_too_short": "yard branch(es) too short for a turnout",
        "siding_no_straight_track": "yard branch(es) with no straight main track near the junction for a turnout",
        "siding_blocked": "yard branch(es) with no room beside other track",
        "siding_cannot_follow": "yard branch(es) leaving at an angle the turnout cannot follow",
        "siding_switch_not_written": "yard branch(es) whose turnout piece was dropped",
        "siding_off_ground": "yard branch(es) whose siding pieces the ground took off",
        "siding_no_main_track": "yard branch(es) on a map with no main-line track",
    }
    parts = [f"{n} {reasons.get(k, k)}" for k, n in sorted((track.get("gaps") or {}).items()) if n]
    if track.get("pieces_too_steep"):
        parts.append(f"{track['pieces_too_steep']} piece(s) dropped: steeper than 3°")
    if track.get("pieces_off_terrain"):
        parts.append(f"{track['pieces_off_terrain']} piece(s) dropped: off the terrain")
    portals = track.get("portals") or {}
    unplaced = int(portals.get("tunnel_ends") or 0) - int(portals.get("placed") or 0)
    if unplaced > 0:
        parts.append(f"{unplaced} tunnel end(s) without a portal")
    lines = [("Railways: left without track: " + "; ".join(parts))] if parts else []
    # #805: a crossing the pieces have no room for is never silent.
    bare = int((track.get("level_crossings") or {}).get("without_plate") or 0)
    if bare:
        lines.append(f"Railways: {bare} level crossing(s) without road plates: the road crosses "
                     "the rail bed at the bed's own height")
    return ". ".join(lines)


def rail_phase3_log(track: dict) -> str:
    """The tunnel portals and catenary (#357) for the
    success line, each only when some were written; empty otherwise."""
    parts = []
    placed = int((track.get("portals") or {}).get("placed") or 0)
    if placed:
        parts.append(f"{placed} tunnel portal(s)")
    catenary = track.get("catenary") or {}
    if catenary.get("masts"):
        parts.append(
            f"{catenary['masts']} catenary mast(s) and {catenary.get('wire_spans', 0)} "
            f"wire span(s) on {catenary.get('electrified_lines', 0)} electrified line(s)"
        )
    sidings = track.get("sidings") or {}
    if sidings.get("laid"):
        offset = sidings.get("offset_m") or {}
        parts.append(
            f"{sidings['laid']} siding(s) on turnouts ({sidings.get('track_km', 0):g} km), "
            f"off their OpenStreetMap lines by {offset.get('median')} m median, "
            f"{offset.get('max')} m at most"
        )
    return ("; " + ", ".join(parts)) if parts else ""


def _rail_crossings(osm_data: dict) -> list:
    """The level crossings of the railways with the road network, ``[lon,
    lat]`` each (#355); empty without rail."""
    if not (osm_data.get("railways") or {}).get("features"):
        return []
    from services.railways import crossing_points

    return crossing_points(osm_data["railways"], osm_data.get("roads"))


def step_prepare_railways(
    osm_data: dict,
    building_features: Optional[dict],
    transformer,
    output_dir: Optional[Path] = None,
    job: Optional[MapGenerationJob] = None,
    track: bool = False,
) -> Optional[dict]:
    """Step 3c (#355): keep the railways that lie on the terrain, and take
    off it the buildings OSM put on the track (with ``track``, off the wider
    bed the track pieces stand on).

    Drops ``osm_data["railways"]`` when none of it is on the terrain, so the
    map is made exactly as it would be without rail. Returns the counts for
    the ``railways`` block, or ``None`` without rail. Run before the
    heightmap: a building that is not placed must not have its plot
    levelled into the bed.
    """
    railways = osm_data.get("railways")
    if not (railways or {}).get("features"):
        return None
    from services.railways import drop_buildings_on_bed, on_terrain

    kept = on_terrain(railways, transformer)
    if not kept["features"]:
        osm_data.pop("railways", None)
        if output_dir is not None:
            (Path(output_dir) / "osm_railways.geojson").unlink(missing_ok=True)
        if job is not None:
            job.feature_sources.pop("railways", None)
        logger.info("Railways: none of the fetched ways lies on the terrain")
        return None
    osm_data["railways"] = kept
    buildings = (building_features or {}).get("buildings") or []
    dropped = drop_buildings_on_bed(buildings, kept, transformer, track=track)
    evicted = (building_features or {}).get("overlap_evicted")
    if evicted:
        # #622: nor may one the overlap pass dropped come back onto the bed.
        waiting = [pair[0] for pair in evicted]
        drop_buildings_on_bed(waiting, kept, transformer, track=track)
        still = {id(b) for b in waiting}
        evicted[:] = [pair for pair in evicted if id(pair[0]) in still]
    if building_features is not None and dropped["dropped"]:
        summary = building_features.setdefault("stats", {})
        summary["on_railway"] = dropped
        summary["total"] = len(buildings)
    if job:
        by_value: dict[str, int] = {}
        for feature in kept["features"]:
            value = (feature.get("properties") or {}).get("railway")
            by_value[value] = by_value.get(value, 0) + 1
        job.add_log(
            f"Railways: {len(kept['features'])} ways on the terrain "
            f"({', '.join(f'{n} {v}' for v, n in sorted(by_value.items()))}); "
            + ("a track bed is laid, and Rail Enfusion Redux track on the main lines"
               if track else "a track bed is laid, no rails")
        )
        if dropped["dropped"]:
            job.add_log(
                f"Railways: skipped {dropped['dropped']} building(s) that "
                f"OpenStreetMap puts on the track"
            )
    return {"buildings_dropped": dropped["dropped"]}


def step_classify_roads(
    osm_data: dict,
    primary_country: str,
    job: Optional[MapGenerationJob] = None,
) -> dict:
    """Step 3b: classify every road once and build the road network, for the
    heightmap, the masks and the splines.

    Returns a copy of ``osm_data`` whose ``roads`` are the network the splines
    are made from: classified (the stamped surface and width, #265), stitched
    into junction-to-junction roads, side-road ends snapped onto the road they
    join, densified. Done here, once and in WGS84, rather than inside each
    consumer: the heightmap levels the ground under these lines, the masks
    paint them and the splines follow them, so the three cannot disagree about
    where a road runs or how wide it is (#317). ``osm_data`` itself is left as
    fetched, so the stamp never reaches ``features.json``.
    """
    from services.road_processor import build_network

    roads = build_network(
        osm_data.get("roads") or {"type": "FeatureCollection", "features": []},
        osm_data.get("land_use"),
        primary_country,
        osm_data.get("forests"),
        osm_data.get("buildings"),
    )
    by_surface: dict[str, int] = {}
    for feature in roads.get("features") or []:
        surface = (feature.get("properties") or {}).get("inferred_surface")
        by_surface[surface] = by_surface.get(surface, 0) + 1
    logger.info(f"Road classification (one pass for masks and splines): {by_surface}")
    sidewalks = roads.get("sidewalk_stats") or {}
    if job and (sidewalks.get("kept_in_built_up") or sidewalks.get("dropped_outside_built_up")):
        # #323: a sidewalk mapped as its own way is kept only in a built-up area.
        job.add_log(
            f"Sidewalks mapped as their own ways: {sidewalks['kept_in_built_up']} "
            f"kept in built-up areas, {sidewalks['dropped_outside_built_up']} left "
            f"out elsewhere (the street's shoulder stands in for them)"
        )
    return {**osm_data, "roads": roads}


def step_plan_river_water(heightmap_result: dict, transformer, job=None):
    """#569: the stretches of the streams, rivers and canals that hold water
    (``services.river_water.plan_river_water``), from the heightmap step's
    carved lines and the finished heightmap. One plan serves the water layer
    and the surface masks, so the masks paint the water the layer writes.

    Returns ``(stretches, stats)``; ``(None, {})`` when there is nothing to
    plan from (no terrain box), and on a failure, which flags the run and
    leaves every flowing line a bare spline as before (never fails the job).
    """
    terrain_size = getattr(transformer, "terrain_size_m", None) if transformer else None
    if not terrain_size or heightmap_result.get("_elevation_array") is None:
        return None, {}
    try:
        from services.river_water import plan_river_water

        stretches, stats = plan_river_water(
            heightmap_result.get("_river_profiles"),
            heightmap_result["_elevation_array"],
            terrain_size,
            lake_level=heightmap_result.get("_lake_level"),
            river_area_level=heightmap_result.get("_river_area_level"),
            sea_mask=heightmap_result.get("_sea_mask"),
            sloping_area_mask=heightmap_result.get("_sloping_river_area_mask"),
            stream_crossings=heightmap_result.get("_stream_crossings") or (),
            building_gap_mask=heightmap_result.get("_stream_gap_mask"),
        )
        logger.info(
            f"River water: {stats['stretches']} wet stretch(es), {stats['wet_km']:.2f} km "
            f"on {stats['lines_wet']} of {stats['lines']} carved line(s); dry km by "
            f"reason {stats['dry_km']}; {stats['lines_dry_type']} ditch/drain and "
            f"{stats['lines_intermittent']} intermittent line(s) dry by type"
        )
        return stretches, stats
    except Exception:  # noqa: BLE001 - a failed step must not fail the job
        logger.warning("Planning the water in rivers and streams failed", exc_info=True)
        from services.degraded_run import mark

        mark(job, "river_water_unavailable")
        return None, {}


def power_corridor_polygons_projected(power: Optional[dict], transformer, origin) -> Optional[dict]:
    """The corridors of the mapped power lines (#636) as a GeoJSON
    FeatureCollection of polygons in the terrain's projected CRS (local
    metres + ``origin``), for the surface masks; ``None`` when the map has
    none or they cannot be read. ``power``: the fetched category, WGS84."""
    if not power or not power.get("features"):
        return None
    try:
        from shapely.affinity import translate
        from shapely.geometry import LineString, mapping

        from services.power_lines import mapped_corridors

        size = getattr(transformer, "terrain_size_m", None)
        ox, oz = origin
        features = []
        for coords, half, family in mapped_corridors(power, transformer, size):
            cut = translate(LineString(coords).buffer(half), ox, oz)
            if not cut.is_empty:
                features.append({
                    "type": "Feature",
                    "geometry": mapping(cut),
                    "properties": {"surface": "power_corridor", "family": family},
                })
        return {"type": "FeatureCollection", "features": features} if features else None
    except Exception:  # noqa: BLE001 - the corridor then keeps its forest floor
        logger.warning("Could not read the power lines' corridors for the masks", exc_info=True)
        return None


def exposed_rock_features(exposed_rock: list, bounds) -> Optional[dict]:
    """#878: ``(rock class, terrain-local polygons)`` pairs as features in the
    masks' projected bounds; None (no such rock) when they cannot be read."""
    try:
        from shapely.affinity import translate
        from shapely.geometry import mapping

        return {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"rock_class": rock_class},
             "geometry": mapping(translate(part, bounds[0], bounds[1]))}
            for rock_class, polygons in exposed_rock
            for polygon in polygons
            for part in getattr(polygon, "geoms", [polygon])
            if part.geom_type in ("Polygon", "MultiPolygon")
        ]}
    except Exception:  # noqa: BLE001 - the masks are made without it
        logger.warning("The mapped bedrock could not be painted", exc_info=True)
        return None


async def step_load_blockig(country_codes, transformer) -> tuple:
    """Lantmäteriet's Blockig mark (#422) and Berg i dagen (#510), from the
    operator's file: ``(result, Berg i dagen in terrain-local metres)``. Read
    once, for the surface masks (#878) and for the stones and the trees."""
    from services.user_geodata import load_blockig, sweref_box, to_terrain_local

    codes = country_codes or []
    result = await asyncio.to_thread(
        load_blockig, codes, sweref_box(transformer) if "SE" in codes else None,
    )
    bare_rock: list = []
    if result.bare_rock:
        try:
            bare_rock = await asyncio.to_thread(to_terrain_local, result.bare_rock, transformer)
        except Exception:  # noqa: BLE001 - a map is always built
            logger.warning("Berg i dagen could not be laid on the terrain", exc_info=True)
    return result, bare_rock


def step_generate_surface_masks(
    elevation_array,
    osm_data: dict,
    bbox: dict,
    target_resolution: float,
    output_dir: Path,
    primary_country: str,
    heightmap_dimensions: Optional[tuple[int, int]] = None,
    job: Optional[MapGenerationJob] = None,
    transformer=None,
    sea_mask=None,
    road_bed_reshaped=None,
    building_features: Optional[dict] = None,
    field_ditch_mask=None,
    river_stretches=None,
    dam_crest=None,
    dam_reshaped=None,
    road_bridges=None,
    golf_photo_path: Optional[Path] = None,
    prepared_ground=None,
    forest_stages=None,
    forest_types=None,
    natural_walls=None,
    exposed_rock: Optional[list] = None,
) -> dict:
    """Step 5: Generate surface masks using the elevation array from step 4.

    ``natural_walls`` (#878, the heightmap step's): the cliffs of the source
    elevation. ``exposed_rock`` (#878): mapped bedrock from any source beside
    the land cover, ``(rock class, polygons)`` pairs, the class of
    ``config.surfaces.EXPOSED_ROCK_SHARE`` and the polygons shapely in
    terrain-local metres (``user_geodata.to_terrain_local``).

    ``forest_stages`` (#750), ``forest_types`` (#749): the real growth stages
    and kinds of Sweden's forests.

    ``golf_photo_path`` (#671): the warped orthophoto, when it is one the
    golf courses can be read from; ``None`` keeps them even lawn.

    ``road_bridges`` (#631, the heightmap step's ``_road_bridges``): the
    bridge decks. The ground close under one is painted as bare gravel, and
    a bridge way that got no deck is painted as the road it is. ``None``:
    the decks are not known and every bridge way is left unpainted.

    ``dam_crest`` / ``dam_reshaped`` (#605, the shape of ``elevation_array``):
    the dams' tops, painted gravel, and their embankments, which are land
    and get no slope rock.

    ``river_stretches`` (``step_plan_river_water``, #569): the wet channel of
    each is painted as the gravel bed, with no grass.

    ``field_ditch_mask``: the ditches cut between crop fields (#488), the
    shape of ``elevation_array``; no crop is painted in them.

    ``sea_mask`` is the open sea the heightmap step carved (#391), the shape
    of ``elevation_array``; its shore gets the sea's sand ring.
    ``road_bed_reshaped`` is the ground the road bed step moved (#434), the
    same shape; no slope rock is painted on it.
    ``building_features`` (``step_extract_buildings``, as the overlap,
    railway and pad steps left it) gives the lawns and yards (#428).
    ``prepared_ground`` (#766, the heightmap step's): the petrol stations and
    bus stops, whose aprons are asphalt."""
    from services.heightmap_generator import project_features_to_terrain
    from services.surface_mask_generator import generate_surface_masks

    # Masks must land on the same ground as the heightmap, which since #203 is
    # the terrain rectangle in the projected CRS — so project the features and
    # rasterise against that rectangle rather than the drawn lat/lon box.
    centre_lat = (bbox["south"] + bbox["north"]) / 2.0
    if transformer is not None and getattr(transformer, "_use_pyproj", False):
        bounds = transformer.terrain_bounds_projected
        # #636: the power lines' corridors, from the lines as mapped (the
        # poles are placed later, by the project generator).
        power_corridors = None
        if power_lines_requested(getattr(job, "options", None)):
            power_corridors = power_corridor_polygons_projected(
                (osm_data or {}).get("power"), transformer, tuple(bounds[:2]),
            )
        # #481: each field keeps the key its lon/lat outline gives, so a field
        # stands or is cut here as it does where the hay bales are placed.
        from services.crop_stage import with_field_keys
        osm_data = {
            k: (with_field_keys(v) if k in ("fields", "land_use") else v)
            for k, v in (osm_data or {}).items()
        }
        osm_data = {
            k: (project_features_to_terrain(v, transformer)
                if isinstance(v, dict) and v.get("features") is not None else v)
            for k, v in (osm_data or {}).items()
        }
        # #428: built in the projected CRS already, so added after the
        # projection above.
        from services.building_yards import yard_features
        osm_data["yards"] = yard_features(
            (building_features or {}).get("buildings"), transformer,
        )
        if prepared_ground is not None:
            from services.prepared_ground import apron_features
            osm_data["yards"]["asphalt"]["features"].extend(
                apron_features(prepared_ground, tuple(bounds[:2])))
        if river_stretches:
            from services.river_water import stretch_polygons_projected
            osm_data["river_bed"] = stretch_polygons_projected(
                river_stretches, tuple(bounds[:2]),
            )
        if power_corridors:
            osm_data["power_corridors"] = power_corridors
        if exposed_rock:
            osm_data["exposed_rock"] = exposed_rock_features(exposed_rock, bounds)
    else:
        bounds = (bbox["west"], bbox["south"], bbox["east"], bbox["north"])

    deck_bare_mask = None
    deck_way_ids = None
    if road_bridges is not None:
        try:
            from services.road_bridges import bare_ground_under_decks, decked_way_ids

            deck_way_ids = decked_way_ids(road_bridges)
            size = getattr(transformer, "terrain_size_m", None)
            if road_bridges and size and elevation_array is not None:
                deck_bare_mask = bare_ground_under_decks(road_bridges, elevation_array, size)
        except Exception:  # noqa: BLE001 - a failed step must not fail the job
            logger.warning("Could not find the ground under the bridge decks", exc_info=True)
            deck_bare_mask = None

    return generate_surface_masks(
        elevation=elevation_array,
        osm_data=osm_data,
        bounds=bounds,
        centre_lat=centre_lat,
        cell_size_m=target_resolution,
        output_dir=output_dir,
        country_code=primary_country,
        heightmap_dimensions=heightmap_dimensions,
        job=job,
        sea_mask=sea_mask,
        road_bed_reshaped=road_bed_reshaped,
        field_ditch_mask=field_ditch_mask,
        dam_crest=dam_crest,
        dam_reshaped=dam_reshaped,
        deck_bare_mask=deck_bare_mask,
        golf_photo_path=golf_photo_path,
        forest_stages=forest_stages,
        forest_types=forest_types,
        deck_way_ids=deck_way_ids,
        natural_walls=natural_walls,
    )


def step_process_roads(
    osm_data: dict,
    primary_country: str,
    output_dir: Path,
    transformer=None,
    elevation_array=None,
    job: Optional[MapGenerationJob] = None,
) -> dict:
    """Step 6: Classify roads and export Enfusion-ready data."""
    from services.road_processor import (
        process_roads, export_roads_geojson, export_roads_spline_csv,
        export_roads_geojson_local, export_roads_reference_csv,
        clip_roads_to_terrain,
    )

    road_result = process_roads(
        road_features=osm_data.get("roads", {}),
        country_code=primary_country,
        job=job,
        land_use=osm_data.get("land_use"),
        forests=osm_data.get("forests"),
    )

    # Clip before exporting. roads.layer clips when it emits splines, so
    # writing the Reference/ files from the unclipped result put vertices
    # off the map (#268) — 6.7% of them on SE_59N_16E. One clip here keeps
    # all four exports, roads.layer and metadata.json on the same geometry.
    road_result = clip_roads_to_terrain(road_result, transformer, job=job)

    # Export original WGS84 GeoJSON
    road_geojson = export_roads_geojson(road_result)
    with open(output_dir / "roads_enfusion.geojson", "w") as f:
        json.dump(road_geojson, f)

    # Export with local coordinates if transformer is available
    if transformer:
        road_geojson_local = export_roads_geojson_local(road_result, transformer)
        with open(output_dir / "roads_enfusion_local.geojson", "w") as f:
            json.dump(road_geojson_local, f)

    # Export CSV (with local coords + elevation if transformer available)
    road_csv = export_roads_spline_csv(
        road_result, transformer=transformer, elevation_array=elevation_array,
    )
    with open(output_dir / "roads_splines.csv", "w", encoding="utf-8") as f:
        f.write(road_csv)

    # Export roads reference CSV for manual prefab setup in Workbench
    reference_csv = export_roads_reference_csv(road_result)
    with open(output_dir / "roads_reference.csv", "w", encoding="utf-8") as f:
        f.write(reference_csv)

    return road_result


def warp_satellite_to_terrain(
    satellite_path: Path,
    transformer,
    fetch_bbox: dict,
    crs: str,
    target_size: tuple[int, int],
    job: Optional[MapGenerationJob] = None,
) -> bool:
    """Step 7b: warp the WGS84 satellite image onto the terrain rectangle.

    The destination is ``transformer.terrain_bounds_projected``: the drawn
    extent *plus* the snap-up margin, the one rectangle the heightmap, the
    surface masks and every spline resolve against (#203). The Terrain Tool
    stretches the image over the whole terrain, so warping it to the drawn
    extent instead scaled it about the map centre and slid it off the roads by
    up to the margin at the edges (#423). The fetch already covers this
    rectangle (#274).
    """
    from services.satellite_service import reproject_satellite_to_terrain_crs

    return reproject_satellite_to_terrain_crs(
        satellite_path=satellite_path,
        src_bbox=(
            fetch_bbox["west"], fetch_bbox["south"],
            fetch_bbox["east"], fetch_bbox["north"],
        ),
        dst_crs=crs,
        dst_bounds=transformer.terrain_bounds_projected,
        target_size=target_size,
        job=job,
    )


def _write_satellite_png(satellite_data: bytes, satellite_path: Path, width: int, height: int) -> str:
    """Write the fetched imagery as the satellite PNG; returns its "WxH"."""
    # Validate and convert to proper PNG — WMS may return JPEG
    # despite FORMAT=image/png request.
    # Also ensure correct dimensions and DPI metadata for Enfusion import.
    try:
        from PIL import Image
        import io

        img = Image.open(io.BytesIO(satellite_data))
        original_format = img.format  # e.g. "JPEG", "PNG"
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Resize to match heightmap dimensions if different
        if img.size != (width, height):
            logger.info(
                f"Resizing satellite image from {img.size[0]}x{img.size[1]} "
                f"to {width}x{height} to match heightmap"
            )
            img = img.resize((width, height), Image.LANCZOS)

        # Save with DPI metadata (required by Enfusion Workbench for import)
        img.save(str(satellite_path), format="PNG", dpi=(96, 96))
        actual_dims = f"{img.size[0]}x{img.size[1]}"
        logger.info(
            f"Saved satellite image as PNG ({actual_dims}, dpi=96, "
            f"original format: {original_format})"
        )
    except Exception as e:
        logger.warning(f"Failed to validate/convert satellite image: {e}, saving raw bytes")
        with open(satellite_path, "wb") as f:
            f.write(satellite_data)
        actual_dims = f"{width}x{height}"
    return actual_dims


async def step_fetch_satellite_imagery(
    bbox: dict,
    target_size_x: int,
    target_size_z: int,
    output_dir: Path,
    country_codes: list[str] | None = None,
    job: Optional[MapGenerationJob] = None,
) -> dict:
    """Step 7: Fetch satellite imagery for the area.

    Uses country-aware dispatch: Swedish maps try Lantmäteriet orthophotos
    (sub-meter) first, falling back to Sentinel-2 Cloudless (10 m).

    Args:
        target_size_x: Satellite image width in pixels (matches heightmap X).
        target_size_z: Satellite image height in pixels (matches heightmap Z).
    """
    from services.satellite_service import fetch_satellite_imagery

    width = target_size_x
    height = target_size_z

    bbox_tuple = (bbox["west"], bbox["south"], bbox["east"], bbox["north"])

    satellite_data, source_name = await fetch_satellite_imagery(
        bbox_tuple, width, height, country_codes=country_codes, job=job
    )

    if satellite_data:
        satellite_path = output_dir / "satellite_map.png"
        # Decoding, resizing and PNG-encoding a full-size image takes ~20 s
        # on a large map: run it in a thread, or the event loop stops
        # answering /status meanwhile (#418).
        actual_dims = await asyncio.to_thread(
            _write_satellite_png, satellite_data, satellite_path, width, height
        )

        return {
            "success": True,
            "file": "satellite_map.png",
            "size_bytes": len(satellite_data),
            "dimensions": actual_dims,
            "source": source_name,
        }
    else:
        logger.warning("Failed to fetch satellite imagery, continuing without it")
        return {
            "success": False,
            "file": None,
            "dimensions": f"{width}x{height}",
            "source": None,
        }


async def step_street_objects(osm_data: dict, bbox: dict, object_packs, job=None) -> Optional[dict]:
    """#766: with Swedish Objects, the petrol stations, recycling
    stations, post boxes and other small objects of the area join the
    landmarks, and a petrol station's shop is marked before the buildings
    are extracted. With Lantmäteriet's buildings, the stations' canopies are
    OSM's roofs (#812). Without the pack nothing is asked for; a failure costs
    only them. Returns the counts, or None."""
    from config.object_packs import SCANDI_OBJECTS

    roofs = (osm_data.get("buildings") or {}).pop("osm_roofs", None) or []
    keys = tuple(pack.key for pack in object_packs or ())
    if SCANDI_OBJECTS.key not in keys:
        return None
    try:
        from services.fuel_stations import resolve_fuel_stations
        from services.osm_service import fetch_street_objects

        points = await fetch_street_objects(bbox, job, _overpass_endpoints(job))
        if not points:
            return None
        buildings = (osm_data.get("buildings") or {}).get("features") or []
        # A canopy Lantmäteriet registered as a building is looked at as the
        # roof: it is no shop. The building stands there all the same when the
        # canopy finds no room (services.landmarks.hold_claimed_buildings).
        same = {r["properties"]["lm_building"] for r in roofs if r["properties"].get("lm_building")}
        outlines = [b for b in buildings if b["properties"].get("osm_id") not in same] + roofs
        points, fuel = await asyncio.to_thread(resolve_fuel_stations, points, outlines, keys)
    except Exception:  # noqa: BLE001 - they are optional
        logger.warning("Street objects not read; none are placed", exc_info=True)
        return None
    landmarks = osm_data.get("landmarks") or _empty_fc()
    osm_data["landmarks"] = {**landmarks, "features": list(landmarks.get("features") or []) + points}
    counts: dict[str, int] = {}
    for point in points:
        kind = point["properties"]["street_object"]
        counts[kind] = counts.get(kind, 0) + 1
    if job:
        job.add_log("Street objects for Swedish Objects: "
                    + ", ".join(f"{n} {kind.replace('_', ' ')}" for kind, n in sorted(counts.items()))
                    + (f"; {fuel['shops']} petrol station shop(s) among the buildings"
                       if fuel["shops"] else ""))
    return {"found": counts, "fuel_stations": fuel}


def step_extract_buildings(
    osm_data: dict,
    primary_country: str,
    job: Optional[MapGenerationJob] = None,
    object_pack: Optional[str | tuple[str, ...]] = None,
) -> dict:
    """Step 3b: the buildings, with their prefab, yaw and box.

    Run before the heightmap (issue #309): the ground is levelled under a
    building whose prefab has a shallow foundation, so the prefab has to be
    chosen first. Step 9 reuses this result instead of extracting again.
    ``object_pack`` is the map's ``config.object_packs`` keys, in order.
    """
    from services.building_fronts import face_buildings_to_roads
    from services.feature_extractor import extract_building_features

    # #605 (owner): the small hut or shed at a dam goes with it; the dam is
    # an embankment now, not a garage.
    if (osm_data.get("dams") or {}).get("features"):
        try:
            from services.dams import drop_buildings_at_dams

            osm_data["buildings"], at_dams = drop_buildings_at_dams(
                osm_data.get("buildings"), osm_data["dams"],
            )
            if at_dams and job:
                job.add_log(f"Dams: {len(at_dams)} building(s) at a dam left out "
                            "(huts and power stations)")
        except Exception as exc:  # noqa: BLE001 - a step may not fail the job
            logger.warning(f"Buildings at dams not checked: {exc}")
    # Plan 5 C: a building inside a military area becomes a military one
    # before the catalogue picks its prefab. A map without one is untouched.
    military_stats = None
    if (osm_data.get("military") or {}).get("features"):
        try:
            from services.military import mark_military_buildings

            military_stats = mark_military_buildings(osm_data, job)
        except Exception as exc:  # noqa: BLE001 - a step may not fail the job
            logger.warning(f"Military buildings not marked: {exc}")
    # #578: shop nodes name the shop they stand in, and a free-standing kiosk
    # gets a booth; every building's shop group is read from its tags.
    shop_stats = None
    if (osm_data.get("buildings") or {}).get("features"):
        try:
            from services.shops import mark_shop_buildings

            shop_stats = mark_shop_buildings(osm_data, object_pack)
        except Exception as exc:  # noqa: BLE001 - a step may not fail the job
            logger.warning(f"Shops not matched to their buildings: {exc}")
        # #588: a shop house's front is its gable, so the extractor needs
        # each candidate's road before it chooses the prefab. Without it a
        # candidate has no road to face and keeps the generic rule.
        try:
            from services.building_fronts import mark_shop_house_roads

            road_stats = mark_shop_house_roads(osm_data)
            if shop_stats is not None:
                shop_stats["shop_house_roads"] = road_stats
        except Exception as exc:  # noqa: BLE001 - a step may not fail the job
            logger.warning(f"Shop-house candidates have no road bearing: {exc}")
    result = extract_building_features(
        osm_data.get("buildings", {}), primary_country, job, object_pack=object_pack,
    )
    if military_stats:
        result.setdefault("stats", {})["military"] = military_stats
    if shop_stats:
        from services.shops import shop_placed_counts

        shop_stats["placed"] = shop_placed_counts(result.get("buildings"))
        fallbacks = (result.get("stats") or {}).get("shop_house_fallbacks")
        if fallbacks:
            shop_stats["shop_house_fallbacks"] = fallbacks
        result.setdefault("stats", {})["shops"] = shop_stats
    # #542: a house's entrance faces its road. A half turn about the box
    # centre, so nothing downstream sees the box move.
    try:
        fronts = face_buildings_to_roads(
            result.get("buildings"), osm_data.get("roads"),
            osm_data.get("water"), osm_data.get("railways"), osm_data.get("landmarks"))
    except Exception as exc:  # noqa: BLE001 - a step may not fail the job
        logger.warning(f"House entrances not turned to their roads: {exc}")
    else:
        result.setdefault("stats", {})["entrances"] = fronts
        if job and fronts["turned"]:
            job.add_log(
                f"Houses: {fronts['turned']} of {fronts['houses']} turned to face "
                "their road with their front door"
            )
    return result


def step_resolve_building_overlaps(
    building_features: Optional[dict],
    transformer,
    job: Optional[MapGenerationJob] = None,
) -> Optional[dict]:
    """Skip the buildings whose prefab would stand inside another's (#310).

    Runs right after ``step_extract_buildings``, before the heightmap, so the
    ground is only levelled for buildings that are placed. The counts go
    into ``building_features["stats"]["overlaps"]``.
    """
    from services.building_overlap import resolve_building_overlaps

    if not building_features or transformer is None:
        return None
    buildings = building_features.get("buildings") or []
    # #622: whom the pass dropped, and for whom. A building that the
    # heightmap step later skips for standing in water gives its neighbour
    # back (generate_heightmap pops the list).
    evicted: list = []
    stats = resolve_building_overlaps(buildings, transformer, evicted_out=evicted)
    building_features["overlap_evicted"] = evicted
    summary = building_features.setdefault("stats", {})
    summary["overlaps"] = stats
    summary["total"] = len(buildings)
    by_type: dict = {}
    for building in buildings:
        kind = building.get("building_type")
        by_type[kind] = by_type.get(kind, 0) + 1
    summary["by_type"] = by_type
    if summary.get("shops"):
        # #578: what stands after the overlap pass, beside what was chosen.
        from services.shops import log_shops_placed, shop_placed_counts

        summary["shops"]["extracted"] = summary["shops"].get("placed", {})
        summary["shops"]["placed"] = shop_placed_counts(buildings)
        log_shops_placed(summary["shops"]["placed"])
    if job and stats["dropped"]:
        job.add_log(
            f"Buildings: skipped {stats['dropped']} of {stats['considered']} "
            f"whose prefab would stand inside another building's (more than "
            f"{stats['max_share']:.0%} of the smaller one)"
        )
    return stats


# Countries whose maps get the pack's road signs (#311): the signs are Swedish.
ROAD_SIGN_COUNTRIES = ("SE",)


async def step_plan_road_signs(
    bbox: dict, primary_country: str, object_packs, transformer,
    job: Optional[MapGenerationJob] = None,
) -> list:
    """Where the road signs go (#311): Swedish maps generated with the SFP
    Objects pack among ``object_packs``, the same switch as its buildings. Fetches the OSM
    points on its own query; any failure means no signs, never a failed job.
    """
    from config.road_signs import SIGN_PACK_KEY

    if (primary_country not in ROAD_SIGN_COUNTRIES or transformer is None
            or SIGN_PACK_KEY not in {pack.key for pack in object_packs or ()}):
        return []
    try:
        from services.osm_service import fetch_road_sign_points
        from services.road_signs import plan_sign_spots

        data = await fetch_road_sign_points(bbox, job, _overpass_endpoints(job))
        spots = await asyncio.to_thread(plan_sign_spots, data, transformer)
    except Exception:  # noqa: BLE001 - signs are optional
        logger.warning("Planning road signs failed; none are placed", exc_info=True)
        return []
    if job and spots:
        give_way = sum(1 for s in spots if s.kind == "give_way")
        job.add_log(f"Road signs: {len(spots)} from OpenStreetMap stops, level "
                    f"crossings, marked crossings and speed-limit changes, "
                    f"{give_way} of them give-way triangles at junctions (#377)")
    return spots


def select_object_packs(options: dict, primary_country: str, job=None):
    """The object packs this map is generated with, first choice first
    (#309, #766).

    The request's ``object_pack`` and ``scandi_objects`` options decide
    (``config.object_packs.resolve_object_packs``). Returns ``(packs,
    reason)`` where ``packs`` is a tuple, empty for the base game only, and
    ``reason`` is ``"default"``, ``"requested"`` or ``"off"``.
    """
    from config.object_packs import (
        OBJECT_PACK_AUTO, OBJECT_PACK_NONE, OBJECT_PACKS, SCANDI_OBJECTS,
        resolve_object_packs,
    )

    options = options or {}
    packs = resolve_object_packs(options, primary_country)
    known = {"object_pack": set(OBJECT_PACKS), "scandi_objects": {SCANDI_OBJECTS.key}}
    forced = False
    for name, keys in known.items():
        option = options.get(name)
        if option in (None, "", OBJECT_PACK_AUTO, OBJECT_PACK_NONE):
            continue
        if isinstance(option, str) and option.strip().lower() in keys:
            forced = True
        else:
            logger.warning(
                f"Unknown {name} option {option!r}; read as \"none\". "
                f"Known packs: {sorted(keys)}"
            )
    if not packs:
        return (), "off"
    names = " and ".join(pack.name for pack in packs)
    message = (
        f"Buildings: {names} "
        + ("(requested)" if forced else f"(default for {primary_country})")
        + ". The project will depend on each of these Workshop addons that "
        "something is placed from: "
        + ", ".join(f"{pack.name} ({pack.addon_guid})" for pack in packs)
    )
    logger.info(message)
    if job:
        job.add_log(message)
    return packs, "requested" if forced else "default"


def step_extract_features(
    osm_data: dict,
    primary_country: str,
    output_dir: Path,
    job: Optional[MapGenerationJob] = None,
    buildings: Optional[dict] = None,
) -> dict:
    """Step 8: Extract structured features (water, forests, buildings).

    ``buildings`` is the result of ``step_extract_buildings`` when it has
    already run; the buildings the heightmap was levelled for are then the
    ones the layer places.
    """
    from services.feature_extractor import extract_all_features

    features = extract_all_features(osm_data, primary_country, job, buildings=buildings)

    with open(output_dir / "features.json", "w") as f:
        json.dump(features, f, default=str)

    return features


def build_surface_assignments(enfusion_gen, metadata: dict) -> dict:
    """The ``surface_assignments.json`` payload (Atlas 2 / v1.4.0).

    Maps every emitted spline name to the surface mask it rides on, plus the
    mask import order. That order is the one ``build_metadata`` derived from
    the PNGs actually written, the same list ``metadata.json`` and
    ``import_manifest.json`` carry, not the full catalogue of surfaces: the
    guide calls this file "the exact import order" (#267).
    """
    return {
        "splines_to_surfaces": enfusion_gen.surface_assignments,
        "surface_import_order": list(
            metadata["surface_masks"]["coverage"]["import_order"]
        ),
        "atlas2_rule": (
            "Import dirt-type surfaces (forest_floor, pine_floor, "
            "asphalt, gravel, dirt, water_edge, sand) before the grass "
            "types (heath, fell, wetland, meadow, grass) "
            "so the parallax map composites correctly."
        ),
        "ambient_prefab": enfusion_gen.ambient_prefab,
        "country_codes": enfusion_gen.country_codes,
        "bootstrap_entity_count": 12,
    }


def build_metadata(
    polygon_coords: list,
    options: dict,
    country_info: dict,
    elevation_result: dict,
    heightmap_result: dict,
    surface_result: dict,
    road_result: dict,
    features: dict,
    satellite_result: dict = None,
    coordinate_transform: dict = None,
    map_name: str = None,
    feature_sources: dict = None,
    degradations: list = None,
    railways: dict = None,
    fields: dict = None,
    osm_unfetched=None,
    worldcover: dict = None,
    unlisted_bridges: dict = None,
) -> dict:
    """Assemble the output metadata.json content.

    ``railways`` (#355): the ``railways.summary`` block of a map with rail;
    a map without rail has no such key (it is made exactly as before).

    ``unlisted_bridges`` (#570): what ``osm_service.note_unlisted_bridges``
    counted, written as ``roads.unlisted_bridges``; ``{"fetched": false}``
    when no road query landed, which is not the same as none.
    """
    from config.enfusion import SURFACE_BASE, mask_import_order, pick_clean_height_scale

    # The PNGs the mask writer actually wrote, and the import order derived
    # from them by the one function the guide and the manifest use too. The
    # writer's coverage stats see every surface array, written or not, so the
    # order is set here rather than there (#267: it listed rock and asphalt
    # on a map that shipped neither).
    surfaces_present = surface_result.get("surfaces_present", surface_result["surfaces"])
    coverage = dict(surface_result.get("coverage") or {})
    coverage["import_order"] = mask_import_order(
        surfaces_present,
        default_surface=coverage.get("recommended_default", SURFACE_BASE),
    )

    metadata = {
        "generator": "Arma Reforger Base Map Generator",
        "version": "1.0.0",
        "generated_at": datetime.utcnow().isoformat(),
        "input": {
            "polygon_coords": polygon_coords,
            "bbox": country_info["bbox"],
            "countries": country_info["countries"],
            "primary_country": country_info["primary_country"],
            "crs": country_info["crs"],
        },
        "options": options,
        "elevation": {
            "source": elevation_result["source"],
            "resolution_m": elevation_result["resolution_m"],
            # Editor-space heights: the terrain is re-datumed so the lowest
            # LAND point is world Y=0 (#165), so these are metres relative to
            # that, not absolute altitude. Water beds are negative.
            "min_elevation_m": heightmap_result["min_elevation"],
            "max_elevation_m": heightmap_result["max_elevation"],
            # Absolute altitude of world Y=0, plus the true real-world span,
            # so the guide can still tell the user where on Earth this sits.
            "land_datum_m": heightmap_result.get("land_datum_m", 0.0),
            "is_coastal_map": heightmap_result.get("is_coastal_map", False),
            "absolute_min_elevation_m": heightmap_result.get(
                "absolute_min_elevation", heightmap_result["min_elevation"]
            ),
            "absolute_max_elevation_m": heightmap_result.get(
                "absolute_max_elevation", heightmap_result["max_elevation"]
            ),
            # #309: how many buildings had the ground levelled under them,
            # and by how much. None when the step did not run.
            "building_pads": heightmap_result.get("building_pads"),
            # #565: the pitches and tracks levelled. Absent without one.
            **({"site_pads": heightmap_result["site_pads"]}
               if heightmap_result.get("site_pads") else {}),
            # #605: the dams raised as embankments (heights in metres above
            # sea, before the land datum). Absent without one.
            **({"dams": heightmap_result["dams"]}
               if heightmap_result.get("dams") else {}),
            # #646: the banks that hold the lakes' water where the shore
            # did not. Absent when none was needed.
            **({"lake_rims": heightmap_result["lake_rims"]}
               if heightmap_result.get("lake_rims") else {}),
            # #826: the streams moved off a road beside them. Absent without one.
            **({"streams_beside_roads": heightmap_result["streams_beside_roads"]}
               if heightmap_result.get("streams_beside_roads") else {}),
            # #831: the paths moved onto the bank of a stream beside them.
            **({"paths_beside_streams": heightmap_result["paths_beside_streams"]}
               if heightmap_result.get("paths_beside_streams") else {}),
            # #317: how much ground the road bed moved. None without a bed.
            "road_bed": heightmap_result.get("road_bed"),
            # #324: False when the user switched road levelling off, which
            # is why there is no bed (and no ditches); `road_bed: None` alone
            # also means a failed bed or a map without roads.
            "road_flatten": road_flatten_requested(options),
            # Encoding scale (round-trips the .asc); not user-facing.
            "height_scale": heightmap_result["height_scale"],
            # Value the user types into the New Terrain dialog (#142). Derived
            # from the absolute elevation span; defaults to the engine default.
            "dialog_height_scale": heightmap_result.get(
                "dialog_height_scale",
                pick_clean_height_scale(
                    heightmap_result["min_elevation"],
                    heightmap_result["max_elevation"],
                ),
            ),
            "height_offset": heightmap_result["height_offset"],
        },
        "heightmap": {
            "dimensions": heightmap_result["dimensions"],
            "terrain_size_m": heightmap_result["terrain_size_m"],
            "grid_cell_size_m": heightmap_result["grid_cell_size_m"],
            "format": "16-bit PNG + ESRI ASCII Grid",
        },
        "surface_masks": {
            "count": surface_result["mask_count"],
            "surfaces": surface_result["surfaces"],
            "surfaces_present": surfaces_present,
            "skipped_surfaces": surface_result.get("skipped_surfaces", []),
            "format": "8-bit grayscale PNG",
            "coverage": coverage,
            "block_saturation": surface_result.get("block_saturation", {}),
            # #430: the crop taken off along forest edges and roads.
            "field_margin": surface_result.get("field_margin"),
            "road_verge": surface_result.get("road_verge"),
            "power_corridor": surface_result.get("power_corridor"),
            "yards": surface_result.get("yards"),
            "grass_variety": surface_result.get("grass_variety"),
            "exposed_rock": surface_result.get("exposed_rock"),
            "crop_stage": surface_result.get("crop_stage"),
            # #630: colour_overlay.png, the golf courses' colours, or None.
            "colour_overlay": surface_result.get("colour_overlay"),
            # #671: the golf ground read from the orthophoto, or why not.
            "golf_photo": surface_result.get("golf_photo"),
        },
        "roads": {
            "total_segments": road_result.get("stats", {}).get("total", 0),
            "by_surface": road_result.get("stats", {}).get("by_surface", {}),
            "by_type": road_result.get("stats", {}).get("by_type", {}),
            "unlisted_bridges": dict(unlisted_bridges) if unlisted_bridges else {"fetched": False},
        },
        "features": features["summary"],
        "enfusion_import": {
            "heightmap_file": "heightmap.asc",
            "heightmap_png": "heightmap.png",
            "surface_masks": [f"surface_{s}.png" for s in surfaces_present],
            "road_data": "roads_enfusion.geojson",
            "road_splines": "roads_splines.csv",
            "recommended_settings": {
                "terrain_grid_size": heightmap_result["terrain_grid_size"],
                "heightmap_resolution_px": heightmap_result["dimensions"],
                "terrain_size": heightmap_result["terrain_size_m"],
                "grid_cell_size": heightmap_result["grid_cell_size_m"],
                "height_scale": heightmap_result["dialog_height_scale"],
                "height_offset": heightmap_result["height_offset"],
                "invert_x_axis": False,
                "invert_z_axis": True,
            },
        },
    }

    # Add satellite imagery info if available
    if satellite_result and satellite_result.get("success"):
        metadata["satellite"] = {
            "file": satellite_result["file"],
            "source": satellite_result.get("source", "Sentinel-2 Cloudless (EOX)"),
            "dimensions": satellite_result["dimensions"],
            "format": "PNG",
        }
        metadata["enfusion_import"]["satellite_map"] = satellite_result["file"]

    # Add coordinate transformation info
    if coordinate_transform:
        metadata["coordinate_transform"] = coordinate_transform

    # Add map name
    if map_name:
        metadata["map_name"] = map_name

    # Per-category vector feature sources (issue #75). Elevation + satellite
    # sources already live under metadata["elevation"]/["satellite"]; this
    # block records who provided the OSM/Lantmäteriet vectors for THIS run.
    if feature_sources:
        metadata["feature_sources"] = dict(feature_sources)

    if railways is not None:
        metadata["railways"] = railways

    # #394 C2: what Jordbruksverket's fields were, and the crop codes that
    # were not in the list and so got the generic field.
    if fields is not None:
        metadata["fields"] = fields

    # #394 G5: land cover ESA WorldCover added where OSM had none.
    if worldcover is not None:
        metadata["worldcover"] = worldcover

    # Configured sources that failed and fell back (services.degraded_run).
    # Always present, so "[]" positively states a clean run; SETUP_GUIDE.md
    # and the results panel both read it from here.
    metadata["degraded_run"] = list(degradations or [])
    # OSM categories whose query failed on every mirror (#395, audit L8), as
    # against fetched and empty. Always present: "[]" says every query landed.
    metadata["osm_unfetched"] = sorted(osm_unfetched or [])

    return metadata


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

# Formats that already carry their own compression. Re-deflating them in the
# export ZIP costs CPU and saves nothing, so they go in stored. Anything not
# listed here is still deflated, which keeps the conservative default for any
# new asset type the pipeline starts emitting.
PRECOMPRESSED_SUFFIXES = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".gif",
    ".edds", ".dds", ".zip", ".gz", ".xz", ".7z",
})


def note_block_saturation(job, surface_result: dict) -> None:
    """Terrain blocks still over Enfusion's 5-surface limit after the
    auto-merge (#395, audit L3) become a degraded-run entry, so the results
    panel and the SETUP_GUIDE banner say so, not only the job log."""
    sat = (surface_result or {}).get("block_saturation") or {}
    count = int(sat.get("violations") or 0)
    if count > 0:
        from services.degraded_run import mark
        mark(job, "surface_blocks_saturated",
             count=str(count), total=str(int(sat.get("total_blocks") or 0)),
             merge=_merge_summary(sat))


def _merge_summary(sat: dict) -> str:
    """What the automatic merge already did (#394 C2 fields), as one
    sentence for the degraded-run detail; empty when the fields are absent."""
    before = sat.get("violations_before_merge")
    if before is None:
        return ""
    merged = sat.get("merged_by_surface") or {}
    taken = ", ".join(f"{name} from {n}" for name, n in
                      sorted(merged.items(), key=lambda kv: (-kv[1], kv[0])))
    return (f" Before the merge {int(before)} blocks were over the limit"
            + (f"; it took out {taken} block(s)." if taken else "."))


def note_satellite_not_reprojected(job) -> None:
    """The satellite warp onto the terrain grid failed, so the image stays
    in WGS84 and can sit tens of metres off the roads. #395 (audit L4): a
    degraded-run entry for the results panel and the SETUP_GUIDE banner, not
    only a log line."""
    job.add_log(
        "Satellite reprojection failed — road/satellite alignment may be off",
        "warning",
    )
    from services.degraded_run import mark
    mark(job, "satellite_not_reprojected")


def verify_zip_archive(zip_file: Path, expected_members: int) -> None:
    """Read the written ZIP back (#395, audit L9): every member's CRC
    (``testzip``) and the member count. Raises ``RuntimeError`` on a corrupt
    or short archive: the ZIP is the only deliverable and the SETUP_GUIDE
    inside it cannot warn about the ZIP itself, so the job fails loudly
    instead of handing out a download that will not unpack."""
    try:
        with zipfile.ZipFile(str(zip_file)) as zf:
            bad = zf.testzip()
            members = len(zf.infolist())
    except (zipfile.BadZipFile, OSError) as exc:
        raise RuntimeError(f"ZIP archive is unreadable: {type(exc).__name__}") from exc
    if bad is not None:
        raise RuntimeError(f"ZIP archive is corrupt: member {bad!r} fails its CRC check")
    if members != expected_members:
        raise RuntimeError(
            f"ZIP archive holds {members} file(s), expected {expected_members}"
        )


def _write_zip_archive(
    output_dir: Path,
    zip_file: Path,
    sanitized_name: str,
    job_id: str,
    job: Optional["MapGenerationJob"] = None,
) -> int:
    """
    Pack *output_dir* into *zip_file* under a ``{sanitized_name}/`` top-level
    folder, returning the uncompressed byte total.

    Split out of :func:`run_generation` so it can run in a worker thread —
    zipping tens of megabytes is the single longest synchronous stretch in the
    pipeline and it sits immediately before completion, so running it inline
    stalled ``/status`` exactly when the Activity Log had the most to say
    (#175). Callers must await it via ``asyncio.to_thread``.

    ``job``, when given, is asked before every file whether it was stopped
    (#653); the half-written archive is removed with the job's files.
    """
    files_to_zip = [p for p in output_dir.rglob("*") if p.is_file()]
    raw_bytes = sum(p.stat().st_size for p in files_to_zip)
    logger.info(
        f"[{job_id}] Packing {len(files_to_zip)} file(s), "
        f"{raw_bytes / (1024 * 1024):.1f} MB uncompressed, into "
        f"{zip_file.name} under {sanitized_name}/"
    )
    with zipfile.ZipFile(str(zip_file), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for done, fpath in enumerate(files_to_zip, start=1):
            if job is not None:
                job.raise_if_cancelled()
            arcname = sanitized_name + "/" + str(fpath.relative_to(output_dir))
            size = fpath.stat().st_size
            # Deflating a PNG re-compresses data that is already deflated:
            # all CPU, no saving. Storing those and compressing only the text
            # assets (.asc, .layer, .ent, .gproj, SETUP_GUIDE.md …) packs the
            # tree ~14x faster for well under 1% more bytes.
            compress_type = (
                zipfile.ZIP_STORED
                if fpath.suffix.lower() in PRECOMPRESSED_SUFFIXES
                else zipfile.ZIP_DEFLATED
            )
            zf.write(str(fpath), arcname, compress_type=compress_type)
            # Narrate the long files individually — a single 200 MB
            # satellite image otherwise looks like the job has hung.
            if size > 5 * 1024 * 1024:
                logger.info(f"  + {arcname} ({size / (1024 * 1024):.1f} MB)")
            if done % 25 == 0:
                logger.info(f"  … zipped {done}/{len(files_to_zip)} files")
    try:
        verify_zip_archive(zip_file, len(files_to_zip))
    except RuntimeError:
        # Never leave a broken archive where /download would serve it.
        zip_file.unlink(missing_ok=True)
        raise
    return raw_bytes


def derive_terrain_grid_projected(
    transformer, cell_size: float,
) -> tuple[int, int]:
    """Derive the terrain grid from the transformer's **projected** extent.

    The terrain lives in a metric CRS, so its size has to come from metres in
    that CRS — not from the spherical ``111320 x cos(lat)`` estimate of the
    drawn lat/lon box, which is a different rectangle (issue #203). Rounds up,
    so the terrain always contains the drawn area; the surplus becomes margin,
    not a scale factor.
    """
    from config.enfusion import snap_terrain_faces

    return (
        snap_terrain_faces(transformer.projected_width / cell_size),
        snap_terrain_faces(transformer.projected_depth / cell_size),
    )


def derive_terrain_grid(
    width_m: float, height_m: float, cell_size: float,
) -> tuple[int, int]:
    """
    Derive the terrain grid size (faces per axis) from a selection in metres.

    Each axis is derived independently — Enfusion supports non-square terrain
    (issue #197) — and snapped to a whole number of 128-face tiles.

    **The metre-to-face division is deliberately not rounded here.** Rounding
    to whole faces first and to whole tiles inside ``snap_to_tile_multiple()``
    second is a double rounding, and the browser's ``deriveAxis()`` does it in
    one step: a 383 m axis is 191.5 faces, which pre-rounds to 192 = exactly
    1.5 tiles and then up to 2, where the single step gives 1.496 tiles and
    therefore 1. The browser snaps the drawn box to its own answer, so any
    divergence ships the user a terrain they did not draw.

    Returns:
        ``(faces_x, faces_z)``, each a multiple of ``TERRAIN_TILE_FACES``.
    """
    from config.enfusion import snap_to_tile_multiple

    return (
        snap_to_tile_multiple(width_m / cell_size),
        snap_to_tile_multiple(height_m / cell_size),
    )


_TERMINAL_STATES = ("completed", "failed", "cancelled")

# #739: JOB_TIMEOUT_MINUTES is the limit for a map up to this many terrain
# pixels (8 km at 2 m); a larger one gets that limit times its size over this,
# up to about 16x for a 32 km map. Its steps take longer in proportion, and
# longer again with the rasters on disk.
TIMEOUT_BASE_PIXELS = 4096 * 4096


def job_timeout_minutes(terrain_px: int) -> float:
    """The wall-clock limit of a job on a terrain of this many pixels."""
    return JOB_TIMEOUT_MINUTES * max(1.0, terrain_px / TIMEOUT_BASE_PIXELS)


def _lengthen_timeout(job: "MapGenerationJob", terrain_px: int) -> None:
    """Move the running job's deadline out to its size's limit (#739)."""
    minutes = job_timeout_minutes(terrain_px)
    extra_s = (minutes - job.timeout_minutes) * 60
    if extra_s <= 0:
        return
    deadline = getattr(job, "_deadline", None)
    if deadline is not None and deadline.when() is not None:
        deadline.reschedule(deadline.when() + extra_s)
    job.timeout_minutes = minutes
    job.add_log(
        f"Large map: the time limit is {minutes / 60:.1f} h "
        f"(JOB_TIMEOUT_MINUTES={JOB_TIMEOUT_MINUTES:g} scaled to its size)"
    )


async def run_generation(job: MapGenerationJob):
    """
    Run the pipeline under JOB_TIMEOUT_MINUTES, then end the job.

    Whatever way the pipeline ends (completed, failed, timed out, cancelled),
    the job leaves here in a terminal state with its output cleanup scheduled.

    The timeout cancels the pipeline at its current ``await``. A step running
    in ``asyncio.to_thread`` cannot be interrupted: the job is failed at once,
    and the worker thread finishes (or stays hung) in the background. If it
    writes to the job folder after the cleanup, the periodic sweep removes
    that later, because the job is no longer live.
    """
    from services.job_queue import get_job_queue

    timeout_s = JOB_TIMEOUT_MINUTES * 60
    from services import job_markers

    # #687: if the server process dies under this job, the next one can say so.
    job_markers.start(job)
    try:
        # #731: wait for this job's turn first. The timeout starts once the
        # job runs, so a long queue does not use up a job's time.
        async with get_job_queue().slot(job):
            async with asyncio.timeout(timeout_s) as deadline:
                # A memory wait inside the pipeline (#687) pushes this back,
                # and #739 lengthens it once the terrain size is known.
                job._deadline = deadline
                job.raise_if_cancelled()  # stopped while still pending
                await _run_pipeline(job)
    except JobCancelled:
        await _finish_cancelled(job)
    except TimeoutError:
        if job.status not in _TERMINAL_STATES:
            msg = (
                f"Generation timed out after {job.timeout_minutes:g} minutes "
                f"(stuck at: {job.current_step})"
            )
            logger.error(f"[{job.job_id}] {msg}")
            job.status = "failed"
            job.current_step = f"Error: {msg}"
            job.close_timing()
            job.errors.append(msg)
            job.add_log(msg, "error")
    finally:
        # Whatever it was waiting for, it waits no more.
        job.wait = None
        job._deadline = None
        # A cancelled job (CancelledError is not an Exception) would otherwise
        # stay "running" for ever, and the output sweep never touches a
        # running job's files (#282).
        if job.status not in _TERMINAL_STATES:
            job.status = "failed"
            job.current_step = "Error: generation was cancelled"
            job.errors.append("Generation was cancelled")
        job_markers.end(job.job_id)
        # Every terminal state gets its output deleted after the retention
        # period, counted from the end of the job (#282). Failed jobs used to
        # keep their partial output for ever.
        try:
            from services.output_cleanup import spawn_cleanup, FILE_RETENTION_MINUTES
            spawn_cleanup(job.job_id, FILE_RETENTION_MINUTES)
        except Exception as e:
            logger.error(f"[{job.job_id}] Could not schedule output cleanup: {e}")


async def _finish_cancelled(job: MapGenerationJob) -> None:
    """
    End a job the owner stopped (#645): remove its files, then mark it.

    The pipeline has unwound, so no step of this job is still writing. The
    files go first and the state changes last: until then the job is still
    "running" to the output sweep and "Stopping..." to the browser.
    """
    try:
        from config import OUTPUT_DIR
        from services.export_service import cleanup_job

        await asyncio.to_thread(cleanup_job, job.job_id, OUTPUT_DIR)
    except Exception as e:
        # The cleanup scheduled in run_generation is the second try.
        logger.error(f"[{job.job_id}] Could not remove the stopped job's files: {e}")
    stopped_at = job.current_step
    job.status = "cancelled"
    job.current_step = "Generation stopped"
    job.close_timing()
    job.completed_at = datetime.utcnow().isoformat()
    job.result = None
    if job.abandoned:
        job.add_log(
            "Left the queue unstarted. Generate again to take a new place in line.",
            "warning",
        )
    else:
        job.add_log("Generation stopped by the user. Partial files were removed.", "warning")
    callback, job.on_cancelled = job.on_cancelled, None
    if callback is not None:
        try:
            callback()
        except Exception as e:
            logger.error(f"[{job.job_id}] on_cancelled failed: {e}")
    logger.info(f"[{job.job_id}] Stopped by the user at: {stopped_at}")


async def _run_pipeline(job: MapGenerationJob):
    """
    Execute the full map generation pipeline.

    This runs as a background task and updates the job status as it progresses.
    Each step is delegated to a standalone function; the orchestrator only
    manages progress tracking and data flow between steps.
    """
    from config import OUTPUT_DIR
    from services.job_log_handler import current_job_var

    output_dir = OUTPUT_DIR / job.job_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # Bind this job to the current async context so JobLogHandler can route
    # every logger.* call from app modules into job.logs. The token is reset
    # in the outer finally block.
    job_token = current_job_var.set(job)
    memory_hold = contextlib.AsyncExitStack()

    try:
        job.status = "running"

        # Step 1: Detect countries (0% -> 10%)
        job.current_step = "Detecting countries..."
        job.progress = 0
        logger.info(f"[{job.job_id}] Step 1: Country detection")
        job.add_log("Detecting countries in selected area...")

        country_info = await step_detect_countries(job.polygon_coords)
        primary_country = country_info["primary_country"]
        bbox = country_info["bbox"]

        job.progress = 10
        job.steps_completed.append({
            "step": "country_detection",
            "countries": country_info["countries"],
            "primary_country": primary_country,
            "crs": country_info["crs"],
        })
        logger.info(
            f"[{job.job_id}] Countries: {country_info['countries']}, "
            f"Primary: {primary_country}, CRS: {country_info['crs']}"
        )
        job.add_log(
            f"Detected countries: {', '.join(country_info['countries'])} (CRS: {country_info['crs']})",
            "success"
        )

        # Step 2: Fetch elevation data (10% -> 25%)
        job.current_step = f"Downloading elevation data ({primary_country})..."
        job.progress = 10
        logger.info(f"[{job.job_id}] Step 2: Elevation acquisition")
        job.add_log(f"Downloading elevation data ({primary_country})...")

        # Terrain grid size = faces per axis = real-world metres ÷ grid cell
        # size, snapped to a valid tile multiple (×128). The heightmap PNG is
        # faces + 1 pixels. Enfusion supports non-square terrain, so each axis
        # is derived independently from the selected bbox.
        from config.terrain import DEFAULT_GRID_CELL_SIZE
        from services.utils.geo import estimate_bbox_dimensions_m

        cell_size = DEFAULT_GRID_CELL_SIZE
        width_m, height_m = estimate_bbox_dimensions_m(bbox)

        # The transformer owns the terrain rectangle, so it has to exist before
        # the grid is sized — the grid is that rectangle divided by the cell
        # size. Built without a terrain size, then told once we know it.
        from services.coordinate_transformer import CoordinateTransformer

        transformer = CoordinateTransformer(
            bbox=bbox, crs=country_info["crs"],
        )
        faces_x, faces_z = derive_terrain_grid_projected(transformer, cell_size)
        transformer.set_terrain_size((faces_x * cell_size, faces_z * cell_size))
        terrain_bounds = transformer.terrain_bounds_projected

        target_size_x = faces_x + 1
        target_size_z = faces_z + 1

        logger.info(
            f"[{job.job_id}] Terrain rectangle ({country_info['crs']}): "
            f"{transformer.projected_width:.0f}x{transformer.projected_depth:.0f} m "
            f"drawn -> {faces_x * cell_size}x{faces_z * cell_size} m terrain "
            f"(margin {(faces_x * cell_size - transformer.projected_width) / 2:.0f}/"
            f"{(faces_z * cell_size - transformer.projected_depth) / 2:.0f} m per side); "
            f"spherical estimate was {width_m:.0f}x{height_m:.0f} m"
        )

        target_size = (target_size_x, target_size_z)
        logger.info(
            f"[{job.job_id}] Terrain grid size: {faces_x}x{faces_z} faces — "
            f"{faces_x * cell_size:.0f}x{faces_z * cell_size:.0f} m in-game "
            f"(bbox {width_m:.0f}x{height_m:.0f} m, "
            f"heightmap {target_size_x}x{target_size_z} px)"
        )
        job.add_log(
            f"Terrain grid size: {faces_x}×{faces_z} faces — "
            f"{faces_x * cell_size:.0f}×{faces_z * cell_size:.0f} m in-game "
            f"(heightmap {target_size_x}×{target_size_z} px)"
        )

        # #687: reserve this job's estimated peak memory before any big raster
        # is allocated. Over the container's limit the kernel kills the whole
        # server and every running job with it; a map that can never fit fails
        # here instead, and one that does not fit beside the others waits.
        # The reservation is released in the finally below.
        from services.memory_budget import get_budget
        from services import big_alloc
        from config import OUTPUT_DIR

        # #739: a large map keeps its rasters in files on disk (page cache the
        # kernel can write back), so a 32 km map fits a 16 GB limit. Decided
        # before the reservation, which is far smaller for such a job.
        terrain_px = target_size_x * target_size_z
        in_files = big_alloc.wanted(terrain_px)
        _lengthen_timeout(job, terrain_px)
        await memory_hold.enter_async_context(
            get_budget().reserve(
                target_size_x, target_size_z, job=job, in_files=in_files,
                spill_dir=big_alloc.spill_directory(OUTPUT_DIR),
            )
        )
        memory_hold.enter_context(
            big_alloc.arrays_in_files(OUTPUT_DIR, terrain_px if in_files else 0, job=job)
        )
        job.current_step = f"Downloading elevation data ({primary_country})..."

        # Pass the heightmap size to the elevation fetcher so it can limit
        # the output resolution.  Fetching at the native sensor resolution
        # (1 m → 15 000 px per axis for a 15 km area) then down-sampling to
        # the actual heightmap size (e.g. 2049) wastes ~1 GB of RAM during
        # the merge step.  We cap elevation to 2× the heightmap vertices so
        # there is still quality headroom for the later bicubic resample.
        #
        # Fetch over the whole terrain rectangle, not the drawn bbox. The grid
        # rounds up, so the terrain has a margin around the drawn area; a DEM
        # fetched over the bbox had nothing there, and the warp nearest-filled
        # it from the DEM's edge row and column (#274). The pixel cap grows by
        # the same span ratio so the source density is unchanged.
        from config.elevation import ELEVATION_FETCH_PAD_M

        ew, es, ee, en = transformer.wgs84_envelope_of_terrain(
            pad_m=ELEVATION_FETCH_PAD_M,
        )
        elevation_bbox = {"west": ew, "south": es, "east": ee, "north": en}
        span_ratio = max(
            (ee - ew) / max(bbox["east"] - bbox["west"], 1e-12),
            (en - es) / max(bbox["north"] - bbox["south"], 1e-12),
        )
        max_vertex = max(target_size_x, target_size_z)
        elevation_result = await until_stopped(job, step_fetch_elevation(
            elevation_bbox, primary_country, job,
            max_pixels=math.ceil(max_vertex * 2 * span_ratio),
            terrain=(terrain_bounds, country_info["crs"]),
        ))

        job.progress = 25
        job.steps_completed.append({
            "step": "elevation_download",
            "source": elevation_result["source"],
            "resolution_m": elevation_result["resolution_m"],
        })
        logger.info(f"[{job.job_id}] Elevation: {elevation_result['source']} ({elevation_result['resolution_m']}m)")
        job.add_log(
            f"Downloaded elevation data from {elevation_result['source']} ({elevation_result['resolution_m']}m resolution)",
            "success"
        )
        note_elevation_fallback(job, elevation_result)

        # Step 3: Fetch geographic features (25% -> 40%)
        # For Sweden: Lantmäteriet APIs (primary) + OSM (roads/buildings)
        # For others: OSM Overpass (all features)
        job.current_step = "Downloading map features (roads, water, forests, buildings)..."
        job.progress = 25
        logger.info(f"[{job.job_id}] Step 3: Geographic feature extraction")
        job.add_log("Fetching map features (roads, water, forests, buildings)...")

        osm_data = await until_stopped(job, step_fetch_features(
            bbox, primary_country, output_dir, job=job
        ))

        if osm_data is None:
            raise RuntimeError(
                "Geographic feature fetch returned no result. All upstream "
                "providers failed; aborting map generation."
            )
        if power_lines_requested(job.options):
            await until_stopped(job, step_fetch_national_power(
                osm_data, bbox, country_info.get("countries") or [primary_country], output_dir, job))
        # #635: Lantmäteriet's paths and tractor roads where OSM has none,
        # before anything reads the roads.
        lm_trails_meta = await until_stopped(job, step_merge_lm_trails(
            osm_data, bbox, country_info.get("countries") or [primary_country], output_dir, job))
        # #390: paved runways and taxiways join the roads before anything
        # reads them (the bed, the masks, the splines).
        from services.aeroways import merge_aeroways_into_roads
        merge_aeroways_into_roads(osm_data, job)
        # #567: a water tower, silo or tank mapped as a building too is the
        # object, not a house: its outline is marked, and the generator
        # places the object there, or the building if the object has no room.
        claim_landmark_buildings(osm_data, job)

        job.progress = 40
        feature_counts = {k: len(v.get("features", [])) for k, v in osm_data.items()}
        job.steps_completed.append({"step": "osm_features", "feature_counts": feature_counts})
        logger.info(f"[{job.job_id}] Geographic features: {feature_counts}")

        # Detect total OSM/Lantmäteriet failure (every collection empty).
        # When this happens the heightmap and terrain still render, but the
        # generated map will have no roads, water, forests, buildings, or land
        # use — the user should know before they start the 30-min Workbench
        # workflow rather than discovering it after import.
        if all(count == 0 for count in feature_counts.values()):
            logger.warning(
                f"[{job.job_id}] All geographic feature queries returned 0 "
                f"features. Possible causes: Overpass outage, an extremely "
                f"remote bbox with no mapped features, or a network issue."
            )
            job.add_log(
                "All geographic feature queries returned zero features. The "
                "terrain will still be generated but it will have no roads, "
                "water, forests, buildings, or land use. Check Overpass "
                "connectivity and verify the selected area actually contains "
                "mapped features.",
                "warning",
            )
        job.add_log(
            f"Features: {feature_counts.get('roads', 0)} roads, "
            f"{feature_counts.get('water', 0)} water, "
            f"{feature_counts.get('forests', 0)} forests, "
            f"{feature_counts.get('buildings', 0)} buildings, "
            f"{feature_counts.get('land_use', 0)} land use",
            "success"
        )
        # #851: a dense map holds far more while its project files are
        # written than its size tells. Now that its features are known, the
        # reservation follows them; it may wait for the maps beside it.
        if in_files:
            from services.memory_budget import estimate_with_features

            await get_budget().raise_for_features(job, estimate_with_features(
                target_size_x, target_size_z,
                feature_counts.get("buildings", 0), feature_counts.get("roads", 0)))

        # Step 3b: choose every building's prefab now, so the heightmap can
        # level the ground under the ones with a shallow foundation (#309).
        object_packs, object_pack_reason = select_object_packs(
            job.options, primary_country, job,
        )
        await until_stopped(job, step_street_objects(osm_data, bbox, object_packs, job))
        building_features = await asyncio.to_thread(
            step_extract_buildings, osm_data, primary_country, job,
            tuple(pack.key for pack in object_packs),
        )
        # #310: attached and close-set footprints would each get a whole
        # prefab, standing inside each other. Decided before the pads.
        await asyncio.to_thread(
            step_resolve_building_overlaps, building_features, transformer, job,
        )
        # #355: the railways on the terrain, and the buildings OSM put on
        # the track taken off it, before any ground is levelled.
        rail_prep = await asyncio.to_thread(
            step_prepare_railways, osm_data, building_features, transformer,
            output_dir, job,
            rail_track_requested(job.options) and road_flatten_requested(job.options),
        )

        # Step 4: Generate heightmap (40% -> 60%)
        job.current_step = "Generating heightmap..."
        job.progress = 40
        logger.info(f"[{job.job_id}] Step 4: Heightmap generation")
        job.add_log("Generating heightmap from elevation data...")

        # target_size (heightmap pixels) was derived from the bbox in step 2.
        target_resolution = cell_size

        # One road classification and one road network feed the heightmap's
        # road bed (here), the masks (step 5) and the splines (step 8), so the
        # ground is levelled and painted where the road is built (#265, #317).
        road_osm_data = await asyncio.to_thread(
            step_classify_roads, osm_data, primary_country, job,
        )
        # #826: a stream drawn along a road gives way to it, once, before the
        # carve, the crossings, the water and the masks read its line.
        from services.streams_beside_roads import streams_beside_roads_step

        osm_data["water"], streams_beside_roads = await asyncio.to_thread(
            streams_beside_roads_step, osm_data.get("water"), road_osm_data.get("roads"),
            transformer, job, railways=osm_data.get("railways"), buildings=building_features,
        )
        road_osm_data["water"] = osm_data["water"]
        # #831: ... and a path drawn along a stream gives way to the stream,
        # before the road bed, the masks and the splines read its line.
        from services.paths_beside_streams import paths_beside_streams_step

        road_osm_data["roads"], paths_beside_streams = await asyncio.to_thread(
            paths_beside_streams_step, road_osm_data.get("roads"), osm_data.get("water"),
            transformer, job, railways=osm_data.get("railways"), buildings=building_features,
            barriers=osm_data.get("barriers"),
        )
        # #843: ... and a house whose prefab reaches over a road is moved off
        # it, on the lines the roads now have, before its ground is levelled.
        from services.houses_off_roads import clear_roads_of_houses_step
        from services.ramps_off_roads import DemGround

        await asyncio.to_thread(
            clear_roads_of_houses_step, building_features, road_osm_data.get("roads"),
            transformer, job, water=osm_data.get("water"), railways=osm_data.get("railways"),
            landmarks=osm_data.get("landmarks"), packs=tuple(pack.key for pack in object_packs),
            track=rail_track_requested(job.options) and road_flatten_requested(job.options),
            # #847: a villa's ramp shows where the ground falls away.
            ground=DemGround(elevation_result["data"], transformer),
        )

        from services.heightmap_generator import ElevationTruncatedError

        # #324: the sidebar's "Flatten terrain along roads" switch.
        road_flatten = road_flatten_requested(job.options)
        # #355 step 2: track pieces on the main lines (they need the bed).
        rail_track = (
            rail_track_requested(job.options) and road_flatten
            and bool((road_osm_data.get("railways") or {}).get("features"))
        )

        try:
            heightmap_result = await asyncio.to_thread(
                step_generate_heightmap,
                dem_bytes=elevation_result["data"],
                osm_data=road_osm_data,
                target_size=target_size,
                target_resolution=target_resolution,
                output_dir=output_dir,
                job=job,
                transformer=transformer,
                building_features=building_features,
                road_flatten=road_flatten,
                rail_track=rail_track,
                primary_country=primary_country,
                object_packs=tuple(pack.key for pack in object_packs),
            )
        except ElevationTruncatedError as e:
            # The national WCS source returned truncated data.
            # Fall back to OpenTopography Copernicus DEM 30m.
            original_source = elevation_result.get("source", "unknown")
            if elevation_result.get("national"):
                # Only a national model that was replaced is a degradation; a
                # country with no national model was on 30 m data anyway.
                from services.degraded_run import mark as _mark_degraded
                _mark_degraded(job, "elevation_truncated", source=original_source)
            logger.warning(
                f"[{job.job_id}] Elevation data from {original_source} was truncated, "
                f"falling back to OpenTopography 30m: {e}"
            )
            job.add_log(
                f"Elevation data from {original_source} was truncated. "
                f"Falling back to OpenTopography Copernicus DEM 30m...",
                "warning"
            )
            job.progress = 42

            # Prefer AWS Open Data (no API key) and fall back to OpenTopography
            # if that fails — both serve identical COP30 data.
            from services.global_dem.cop30_aws import cop30_hosts, fetch_elevation_cop30_aws
            from services.elevation_service import fetch_elevation_opentopography

            fallback_data = await until_stopped(
                job, fetch_elevation_cop30_aws(elevation_bbox, job=job))
            fallback_source_label = cop30_hosts(elevation_bbox)
            if not fallback_data:
                fallback_data = await until_stopped(
                    job, fetch_elevation_opentopography(elevation_bbox, "COP30"))
                fallback_source_label = "OpenTopography"
            if not fallback_data:
                raise RuntimeError(
                    f"Elevation data from {original_source} was truncated, "
                    f"and both AWS and OpenTopography fallbacks also failed."
                )

            elevation_result["data"] = fallback_data
            elevation_result["source"] = f"Copernicus DEM GLO-30 ({fallback_source_label}, fallback)"
            elevation_result["resolution_m"] = 30
            elevation_result["crs"] = "EPSG:4326"
            job.add_log(f"Downloaded fallback elevation from {fallback_source_label} (30m)", "success")

            try:
                heightmap_result = await asyncio.to_thread(
                    step_generate_heightmap,
                    dem_bytes=fallback_data,
                    osm_data=road_osm_data,
                    target_size=target_size,
                    target_resolution=target_resolution,
                    output_dir=output_dir,
                    job=job,
                    transformer=transformer,
                    building_features=building_features,
                    road_flatten=road_flatten,
                    rail_track=rail_track,
                    primary_country=primary_country,
                    object_packs=tuple(pack.key for pack in object_packs),
                )
            except ElevationTruncatedError as e2:
                # Fallback also looks truncated — most likely a coastal/ocean
                # selection where >50% of pixels are at sea level (0 m).
                raise RuntimeError(
                    f"Elevation data for this area appears to be mostly ocean or sea level. "
                    f"Please select an area with sufficient land coverage. "
                    f"Detail: {e2}"
                ) from None
            job.add_log(
                "Heightmap generated using OpenTopography 30m fallback",
                "warning"
            )

        # Free raw GeoTIFF bytes from elevation_result — no longer needed.
        # For Sweden STAC this can be ~192 MB. The heightmap pipeline has
        # already extracted the numpy array, so we only keep the metadata.
        elevation_result["data"] = None

        job.progress = 60
        job.steps_completed.append({
            "step": "heightmap",
            "dimensions": heightmap_result["dimensions"],
            "terrain_size": heightmap_result["terrain_size_m"],
            "elevation_range": f"{heightmap_result['min_elevation']:.1f}m - {heightmap_result['max_elevation']:.1f}m",
        })
        logger.info(
            f"[{job.job_id}] Heightmap generated: {heightmap_result['dimensions']} pixels, "
            f"{heightmap_result['terrain_size_m']}m terrain, "
            f"elevation range: {heightmap_result['min_elevation']:.1f}m - {heightmap_result['max_elevation']:.1f}m"
        )
        job.add_log(
            f"Generated heightmap: {heightmap_result['dimensions']} ({heightmap_result['terrain_size_m']}m terrain), "
            f"elevation range: {heightmap_result['min_elevation']:.1f}m - {heightmap_result['max_elevation']:.1f}m",
            "success"
        )

        # #569: where the streams, rivers and canals hold water. Planned once,
        # for the surface masks (their wet bed) and the water layer.
        heightmap_result["streams_beside_roads"] = streams_beside_roads
        heightmap_result["paths_beside_streams"] = paths_beside_streams
        river_stretches, river_plan_stats = await asyncio.to_thread(
            step_plan_river_water, heightmap_result, transformer, job,
        )
        if river_plan_stats.get("stretches"):
            job.add_log(
                f"Planned water in {river_plan_stats['stretches']} stretch(es) of streams, "
                f"rivers and canals ({river_plan_stats['wet_km']:.1f} km)"
            )

        # Step 6: Coordinate transformer + satellite imagery (60% -> 62%)
        # #671: before the surface masks, which read golf courses from it.
        # The transformer is needed BEFORE the satellite fetch so we can compute
        # the WGS84 envelope of the projected terrain rectangle and fetch a region
        # that fully covers it. Without this, the WGS84-axis-aligned fetch bbox
        # leaves two corners of the projected destination uncovered (see #58).
        # `transformer` was built before the grid was sized (step 2) — it is
        # what defined the terrain rectangle, so do not rebuild it here.
        terrain_size_m = transformer.terrain_size_m

        # Render the satellite texture at higher resolution than the heightmap.
        # The diffuse texture imported via Terrain Tool > Import Satellite Map
        # is independent of the heightmap vertex grid, so we can preserve much
        # more of the source detail (Lantmäteriet STAC Bild is 0.16 m/px, vs
        # the heightmap's ~2.4 m/px at 2049 vertices on a 5 km map — fixes #67).
        from services.satellite_service import (
            compute_satellite_fetch_dims,
            compute_satellite_target_dims,
        )

        sat_target_x, sat_target_z = compute_satellite_target_dims(
            target_size_x, target_size_z,
        )

        # If the transformer uses a projected CRS, expand the WGS84 fetch box to
        # the envelope of the projected rectangle and scale the fetch dimensions
        # proportionally to keep the same pixel density. This fixes the diagonal
        # tilt / corner crop caused by source-extent mismatch in reprojection.
        sat_fetch_bbox = bbox
        sat_fetch_w = sat_target_x
        sat_fetch_h = sat_target_z
        if transformer._use_pyproj:
            # The terrain rectangle, margin included (#274), not just the
            # projected extent of the drawn box.
            env_w, env_s, env_e, env_n = transformer.wgs84_envelope_of_terrain()
            sat_fetch_bbox = {
                "west": env_w,
                "south": env_s,
                "east": env_e,
                "north": env_n,
            }
            orig_lon_span = bbox["east"] - bbox["west"]
            orig_lat_span = bbox["north"] - bbox["south"]
            if orig_lon_span > 0 and orig_lat_span > 0:
                ratio_x = (env_e - env_w) / orig_lon_span
                ratio_y = (env_n - env_s) / orig_lat_span
                # Clamp to SATELLITE_MAX_FETCH_DIM, not SATELLITE_MAX_DIM:
                # the envelope covers more ground than the terrain, so clamping
                # the fetch to the *output* cap handed the reprojection a source
                # below target density and it upsampled the difference back out.
                # The output PNG is still capped at SATELLITE_MAX_DIM by
                # compute_satellite_target_dims - only the fetch grows.
                sat_fetch_w, sat_fetch_h = compute_satellite_fetch_dims(
                    sat_target_x, sat_target_z, ratio_x, ratio_y,
                )
                logger.info(
                    f"[{job.job_id}] Satellite fetch {sat_fetch_w}x{sat_fetch_h} px "
                    f"over the projected envelope (ratio {ratio_x:.3f}x{ratio_y:.3f}) "
                    f"-> {sat_target_x}x{sat_target_z} px after reprojection"
                )

        job.current_step = "Downloading satellite imagery..."
        job.progress = 60
        logger.info(f"[{job.job_id}] Step 6: Satellite imagery")
        if primary_country == "SE":
            job.add_log("Downloading satellite imagery (trying Lantmäteriet historical orthophotos, then Sentinel-2)...")
        else:
            job.add_log("Downloading satellite imagery from Sentinel-2 Cloudless...")

        # #750, #749: Sweden's real clear-cuts and young forest, and what its
        # forests are made of, over the terrain rectangle, alongside the
        # imagery. None elsewhere, and when a service fails: the forests then
        # keep their made-up stands and their outline's kind.
        from services.forest_stage_source import fetch_forest_ground

        satellite_result, (forest_stages, forest_types) = await until_stopped(job, asyncio.gather(
            step_fetch_satellite_imagery(
                bbox=sat_fetch_bbox,
                target_size_x=sat_fetch_w,
                target_size_z=sat_fetch_h,
                output_dir=output_dir,
                country_codes=country_info.get("countries", []),
                job=job,
            ),
            fetch_forest_ground(
                transformer, primary_country, osm_data.get("forests"),
                osm_data.get("buildings"), job,
            ),
        ))

        job.progress = 62
        sat_source = satellite_result.get("source", "Sentinel-2 Cloudless")
        if satellite_result["success"]:
            job.steps_completed.append({
                "step": "satellite_imagery",
                "file": satellite_result["file"],
                "dimensions": satellite_result["dimensions"],
                "source": sat_source,
            })
            logger.info(f"[{job.job_id}] Satellite imagery: {satellite_result['file']} ({satellite_result['dimensions']}) from {sat_source}")
            job.add_log(
                f"Downloaded satellite imagery from {sat_source}: {satellite_result['file']} ({satellite_result['dimensions']})",
                "success"
            )
        else:
            logger.warning(f"[{job.job_id}] Satellite imagery download failed, continuing without it")
            job.add_log("Satellite imagery download failed (continuing without it)", "warning")

        # Step 7: Coordinate transformation logging
        # (Transformer was created above, before the satellite fetch.)
        job.current_step = "Setting up coordinate transformation..."
        job.progress = 62
        logger.info(f"[{job.job_id}] Step 7: Coordinate transformation")

        coord_verification = transformer.get_verification_data()
        job.add_log(
            f"Coordinate transform: {coord_verification['method']} ({country_info['crs']}), "
            f"projected {coord_verification['projected_width_m']:.0f}m x {coord_verification['projected_depth_m']:.0f}m",
            "success"
        )
        job.steps_completed.append({
            "step": "coordinate_transform",
            "method": coord_verification["method"],
            "crs": country_info["crs"],
        })

        # Step 7b: Reproject satellite image to terrain CRS (fixes road/satellite alignment)
        # The satellite is fetched in WGS84 (linear lat/lon). Roads and the heightmap use
        # a projected CRS (e.g. EPSG:3006 for Sweden). At high latitudes the EPSG:3006 grid
        # is rotated relative to WGS84, causing up to ~90 m of displacement across a 5 km
        # terrain. Reprojecting the satellite to the same CRS fixes this.
        reproject_ok = False
        if (
            satellite_result.get("success")
            and transformer._use_pyproj
        ):
            satellite_path = output_dir / "satellite_map.png"
            if satellite_path.exists():
                reproject_ok = await asyncio.to_thread(
                    warp_satellite_to_terrain,
                    satellite_path,
                    transformer,
                    sat_fetch_bbox,
                    country_info["crs"],
                    (sat_target_x, sat_target_z),
                    job,
                )
                if reproject_ok:
                    job.add_log(
                        f"Reprojected satellite image to {country_info['crs']} "
                        f"for road/terrain alignment",
                        "success",
                    )
                else:
                    note_satellite_not_reprojected(job)

            # Record what actually shipped. step_fetch_satellite_imagery
            # reports the *fetch* size, which is the WGS84 envelope of the
            # projected extent and so both larger and a different shape than
            # the final texture (5125x2822 fetched vs 5124x2564 written, on
            # the map that exposed this). Metadata that misstates the
            # satellite's aspect ratio is actively misleading now that
            # terrain can be rectangular (issue #197).
            if satellite_path.exists():
                try:
                    from PIL import Image

                    def _read_size(path):
                        with Image.open(path) as img:
                            return img.size

                    sat_w, sat_h = await asyncio.to_thread(
                        _read_size, satellite_path
                    )
                    satellite_result["dimensions"] = f"{sat_w}x{sat_h}"
                    # steps_completed recorded the fetch size a moment ago.
                    for step in job.steps_completed:
                        if step.get("step") == "satellite_imagery":
                            step["dimensions"] = f"{sat_w}x{sat_h}"
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Could not read final satellite dimensions: %s", exc
                    )

        # #671: the orthophoto, warped onto the terrain rectangle, from which
        # the masks read what OSM leaves open of a golf course. Only a real
        # orthophoto fine enough to see a green, on the masks' rectangle.
        golf_photo_path = None
        try:
            from services.golf_ortho import photo_is_usable
            satellite_path = output_dir / "satellite_map.png"
            sat_w = None
            dims = str(satellite_result.get("dimensions") or "")
            if "x" in dims:
                sat_w = int(dims.split("x")[0])
            usable, why = photo_is_usable(
                sat_source if satellite_result.get("success") else None,
                (terrain_size_m[0] / sat_w) if sat_w and terrain_size_m else None,
            )
            if usable and transformer._use_pyproj and not reproject_ok:
                usable, why = False, "the photo is not on the terrain grid"
            if usable and satellite_path.exists():
                golf_photo_path = satellite_path
            else:
                logger.info(f"[{job.job_id}] Golf courses not read from the photo: {why}")
        except Exception:  # noqa: BLE001 - the even lawn is the fallback
            logger.warning("Could not judge the photo for the golf courses", exc_info=True)

        # Step 5: Generate surface masks (62% -> 75%)
        # Reuses the elevation array from step 4 — no DEM re-parsing needed.
        job.current_step = "Generating surface masks..."
        job.progress = 62
        logger.info(f"[{job.job_id}] Step 5: Surface mask generation")
        job.add_log(
            "Generating surface masks (grass, forest, pine, asphalt, gravel, crop, row crop, dirt, "
            "rock, sand, water edge, wetland, heath, fell, meadow)..."
        )

        # Heightmap is at vertex resolution (N+1); surface weight masks must be
        # at face resolution (N). At vertex resolution, Workbench's NVTT bake
        # crashes in nvtt::CubeSurface::toGamma on the first manual paint
        # stroke after import. (Issue #100)
        hm_dims_str = heightmap_result["dimensions"]
        hm_w, hm_h = (int(p) for p in hm_dims_str.split("x"))
        mask_dims = (hm_w - 1, hm_h - 1)

        # #422, #878: Lantmäteriet's Blockig mark and Berg i dagen, from the
        # operator's file: the bare rock is painted here, and both are the
        # stones' in step 11.
        from config.surfaces import BERG_I_DAGEN_ROCK_CLASS

        blockig_result, bare_rock_terrain = await step_load_blockig(
            country_info.get("countries"), transformer,
        )

        # `road_osm_data` (classified before step 4) feeds the masks here and
        # the splines in step 8, so a road's paint and its spline agree (#265).
        surface_result = await asyncio.to_thread(
            step_generate_surface_masks,
            elevation_array=heightmap_result["_elevation_array"],
            osm_data=road_osm_data,
            bbox=bbox,
            target_resolution=target_resolution,
            output_dir=output_dir,
            primary_country=primary_country,
            heightmap_dimensions=mask_dims,
            job=job,
            transformer=transformer,
            sea_mask=heightmap_result.get("_sea_mask"),
            road_bed_reshaped=heightmap_result.get("_road_bed_reshaped"),
            field_ditch_mask=heightmap_result.get("_field_ditch_mask"),
            building_features=building_features,
            river_stretches=river_stretches,
            dam_crest=heightmap_result.get("_dam_crest"),
            dam_reshaped=heightmap_result.get("_dam_reshaped"),
            road_bridges=heightmap_result.get("_road_bridges"),
            golf_photo_path=golf_photo_path,
            forest_stages=forest_stages,
            forest_types=forest_types,
            prepared_ground=heightmap_result.get("_prepared_ground"),
            natural_walls=heightmap_result.pop("_natural_walls", None),
            exposed_rock=[(BERG_I_DAGEN_ROCK_CLASS, bare_rock_terrain)],
        )

        job.progress = 75
        # Name the masks that were written, not every surface the generator
        # computed: "Created 1 surface masks: grass, forest_floor, ..." was
        # one more list disagreeing with the files (#267).
        written_surfaces = surface_result.get("surfaces_present", surface_result["surfaces"])
        note_block_saturation(job, surface_result)
        job.steps_completed.append({
            "step": "surface_masks",
            "mask_count": surface_result["mask_count"],
            "surfaces": written_surfaces,
        })
        logger.info(
            f"[{job.job_id}] Surface masks: {surface_result['mask_count']} masks "
            f"({', '.join(written_surfaces)})"
        )
        job.add_log(
            f"Created {surface_result['mask_count']} surface masks: {', '.join(written_surfaces)}",
            "success"
        )

        # Step 8: Process roads (78% -> 82%)
        job.current_step = "Processing road network..."
        job.progress = 78
        logger.info(f"[{job.job_id}] Step 8: Road processing")
        job.add_log("Processing road network and classifying road types...")

        # A large map's heightmap is a file, and the mask step has pushed it
        # out of memory: read it back in one sweep before the steps that read
        # a height per vertex (big_alloc.warm). No-op on a map held in memory.
        await asyncio.to_thread(big_alloc.warm, heightmap_result.get("_elevation_array"))

        # Pure CPU + file IO (classify, clip, four exports): in a thread,
        # or /status stops answering for ~20 s on a large map (#418).
        road_result = await asyncio.to_thread(
            step_process_roads, road_osm_data, primary_country, output_dir,
            transformer=transformer,
            elevation_array=heightmap_result.get("_elevation_array"),
            job=job,
        )

        job.progress = 82
        road_stats = road_result.get("stats", {})
        road_total = road_stats.get("total", 0)
        road_by_surface = road_stats.get("by_surface", {})
        job.steps_completed.append({
            "step": "road_processing",
            "road_count": road_total,
            "by_surface": road_by_surface,
        })
        surface_breakdown = ", ".join([f"{k}: {v}" for k, v in road_by_surface.items()])
        logger.info(
            f"[{job.job_id}] Roads: {road_total} segments "
            f"({surface_breakdown})"
        )
        job.add_log(
            f"Processed {road_total} road segments. By surface: {surface_breakdown}",
            "success"
        )

        # Step 9: Extract features (82% -> 86%)
        job.current_step = "Extracting map features..."
        job.progress = 82
        logger.info(f"[{job.job_id}] Step 9: Feature extraction")
        job.add_log("Extracting water bodies, forests, and building details...")

        features = await asyncio.to_thread(
            step_extract_features, osm_data, primary_country, output_dir, job,
            building_features,
        )

        job.progress = 86
        job.steps_completed.append({"step": "feature_extraction", "summary": features["summary"]})
        logger.info(f"[{job.job_id}] Features: {features['summary']}")
        summary = features["summary"]
        job.add_log(
            f"Extracted features: {summary.get('lakes', 0)} lakes, {summary.get('rivers', 0)} rivers, "
            f"{summary.get('forest_areas', 0)} forests, {summary.get('buildings', 0)} buildings",
            "success"
        )

        # Step 10: Build metadata (86% -> 87%)
        job.current_step = "Building metadata..."
        job.progress = 86

        map_name = job.options.get("map_name", "")
        if not map_name:
            # Auto-generate from country + approximate coordinates
            center_lat = (bbox["south"] + bbox["north"]) / 2
            center_lon = (bbox["west"] + bbox["east"]) / 2
            map_name = f"{primary_country}_{abs(center_lat):.0f}{'N' if center_lat >= 0 else 'S'}_{abs(center_lon):.0f}{'E' if center_lon >= 0 else 'W'}"

        metadata = build_metadata(
            polygon_coords=job.polygon_coords,
            options=job.options,
            country_info=country_info,
            elevation_result=elevation_result,
            heightmap_result=heightmap_result,
            surface_result=surface_result,
            road_result=road_result,
            features=features,
            satellite_result=satellite_result,
            coordinate_transform=coord_verification,
            map_name=map_name,
            feature_sources=job.feature_sources,
            degradations=job.degradations,
            osm_unfetched=getattr(job, "osm_unfetched", None),
            railways=_railways_block(
                road_osm_data, transformer, rail_prep, heightmap_result,
            ),
            fields=job.fields_summary,
            worldcover=job.worldcover_summary,
            unlisted_bridges=getattr(job, "unlisted_bridges", None),
        )

        # Step 10b: Validate the raster dimension/encoding contract and harden
        # PNG encodings. A mismatched mask/heightmap size or an unexpected
        # channel/profile is a documented first-paint crash trigger
        # (#100/#111/#115/#138). Non-fatal: log loudly, record in metadata.
        try:
            from services.raster_contract import validate_and_harden_rasters

            grid = str(heightmap_result.get("terrain_grid_size", "")).split("x")
            faces_x = int(grid[0])
            faces_z = int(grid[1]) if len(grid) > 1 else faces_x
            raster_report = await asyncio.to_thread(
                validate_and_harden_rasters, output_dir, faces_x, faces_z, job=job
            )
            metadata["raster_validation"] = raster_report
            if raster_report["fixes"]:
                job.add_log(
                    f"Hardened raster encodings: {', '.join(raster_report['fixes'])}",
                    "info",
                )
            if raster_report["ok"]:
                job.add_log("Raster dimension/encoding contract OK", "success")
            else:
                job.add_log(
                    f"Raster contract found {len(raster_report['issues'])} "
                    f"issue(s) — see metadata.json raster_validation",
                    "warning",
                )
        except Exception as exc:  # noqa: BLE001 - validation must never abort
            logger.warning(f"[{job.job_id}] Raster contract validation skipped: {exc}")

        # #309, #766: which object packs the buildings were chosen from, in
        # order (`selected`: the first, as when there was one). The
        # `dependencies` list is filled in after the project is written,
        # from what the layers actually contain.
        metadata["object_pack"] = {
            "selected": object_packs[0].key if object_packs else None,
            "packs": [pack.key for pack in object_packs],
            "reason": object_pack_reason,
            "dependencies": [],
        }

        with open(output_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        # Step 11: Generate Enfusion project files (87% -> 92%)
        job.current_step = "Generating Enfusion project files..."
        job.progress = 87
        logger.info(f"[{job.job_id}] Step 11: Enfusion project generation")
        job.add_log("Generating Enfusion Workbench project files...")

        from services.enfusion_project_generator import EnfusionProjectGenerator, sanitize_project_name

        sanitized_name = sanitize_project_name(map_name)
        road_signs = await step_plan_road_signs(
            bbox, primary_country, object_packs, transformer, job,
        )
        # #422: Lantmäteriet's Blockig mark, read before the masks.
        from services.user_geodata import sweref_box, to_terrain_local

        blockig_meta = note_blockig(job, blockig_result)
        blockig_local = (
            await asyncio.to_thread(to_terrain_local, blockig_result.polygons, transformer)
            if blockig_result.polygons else []
        )
        # Owner answer 4 on #510: Berg i dagen (bare rock) from the same file.
        bare_rock_local = bare_rock_terrain if rock_groups_requested(job.options) else []

        # Forest decoration phase 3: Lantmäteriet's springs (Topografi 10,
        # else 50) join the OSM landmark points as natural=spring.
        landmark_features = osm_data.get("landmarks")
        lm_springs_meta = None
        if rock_groups_requested(job.options):
            from services.user_geodata import load_points, points_to_lonlat

            springs_result = await asyncio.to_thread(
                load_points, "spring", country_info.get("countries", []),
                sweref_box(transformer) if "SE" in (country_info.get("countries") or []) else None,
            )
            lm_springs_meta = note_lm_points(job, springs_result)
            if springs_result.points:
                landmark_features, added = merge_lm_springs(
                    landmark_features, points_to_lonlat(springs_result.points))
                lm_springs_meta["added"] = added
        # #629: Lantmäteriet's masts (Topografi 50) join them as man_made=mast.
        landmark_features, lm_masts_meta = await step_lm_masts(
            landmark_features, country_info.get("countries", []), transformer, job)
        # #765: and its road barriers, which get a bar gate.
        lm_bar_gates, lm_bar_gates_meta = await step_lm_bar_gates(
            country_info.get("countries", []), transformer, job)

        # #490: the place names (national gazetteer, else OSM).
        place_names, place_block = await step_place_names(
            osm_data, primary_country, transformer, job,
        )

        enfusion_gen = EnfusionProjectGenerator(
            map_name=sanitized_name,
            metadata=metadata,
            road_data=road_result,
            transformer=transformer,
            elevation_array=heightmap_result.get("_elevation_array"),
            forest_features=osm_data.get("forests"),
            tree_features=osm_data.get("trees"),
            land_use_features=osm_data.get("land_use"),
            field_features=osm_data.get("fields"),
            water_features=osm_data.get("water"),
            building_data=features.get("buildings"),
            country_codes=country_info.get("countries", []),
            water_bed_mask=heightmap_result.get("_water_bed_mask"),
            lake_level=heightmap_result.get("_lake_level"),
            ditch_mask=heightmap_result.get("_ditch_mask"),
            ditch_entrances=heightmap_result.get("_ditch_entrances"),
            road_signs=road_signs,
            stream_crossings=heightmap_result.get("_stream_crossings"),
            path_fords=heightmap_result.get("_path_fords"),
            river_stretches=river_stretches,
            river_plan_stats=river_plan_stats,
            river_area_level=heightmap_result.get("_river_area_level"),
            field_ditch_crossings=heightmap_result.get("_field_ditch_crossings"),
            field_ditch_lines=heightmap_result.get("_field_ditch_lines"),
            field_ditch_mask=heightmap_result.get("_field_ditch_mask"),
            rail_features=road_osm_data.get("railways"),
            rail_track=rail_track,
            apron_features=osm_data.get("aprons"),
            rail_crossings=_rail_crossings(road_osm_data) if rail_track else None,
            power_features=osm_data.get("power"),
            power_lines=power_lines_requested(job.options),
            power_feeders=power_feeders_requested(job.options),
            forest_decor=forest_decor_requested(job.options),
            ruins_only=ruins_only_requested(job.options),
            barrier_features=osm_data.get("barriers"),
            road_bridges=heightmap_result.get("_road_bridges"),
            road_bridge_plan_stats=heightmap_result.get("_road_bridge_plan_stats"),
            road_bridge_seat_stats=(heightmap_result.get("road_bed") or {}).get("bridges"),
            landmark_features=landmark_features,
            military_features=osm_data.get("military"),
            lm_bar_gates=lm_bar_gates,
            place_names=place_names,
            blockig_polygons=blockig_local,
            bare_rock_polygons=bare_rock_local,
            rock_groups=rock_groups_requested(job.options),
            edge_barriers=edge_barriers_requested(job.options),
            road_tags=road_tags_by_way(osm_data.get("roads")),
            forest_furniture=forest_furniture_requested(job.options),
            object_packs=tuple(pack.key for pack in object_packs),
            country=primary_country,
            prepared_ground=heightmap_result.get("_prepared_ground"),
            forest_stages=forest_stages,
            forest_types=forest_types,
        )
        # generate_all is pure CPU + file IO (shapely unions, RDP, layer
        # writing) and used to run inline on the event loop. On a large map
        # that froze the whole app for the duration — /status stopped
        # answering, the browser Activity Log stalled, and the job looked hung
        # (#170). asyncio.to_thread copies the contextvars, so the job log tee
        # in job_log_handler still routes records to the right job.
        await asyncio.to_thread(big_alloc.warm, heightmap_result.get("_elevation_array"))
        enfusion_files = await asyncio.to_thread(
            enfusion_gen.generate_all, output_dir, job=job
        )

        # #658: the scenario's preview picture (import_manifest.json).
        metadata["mission_preview"] = enfusion_gen.preview
        # #308: what was planted, from the count written to the layer.
        note_forest_trees(job, metadata, enfusion_gen.tree_summary())
        # #422: the stones scattered by land class.
        note_stones(job, metadata, enfusion_gen.stone_summary(), blockig_meta)
        # Forest decoration, phase 1: dead wood and understory.
        metadata["forest_decor"] = enfusion_gen.forest_decor_summary()
        # Forest decoration phase 2: deer stands, feed racks, anthills,
        # bark-beetle traps and timber stacks.
        metadata["forest_furniture"] = enfusion_gen.forest_furniture_summary()
        furniture_message = forest_furniture_log(metadata["forest_furniture"])
        if furniture_message:
            job.add_log(furniture_message, "success")
        # #883: the buildings written as ruins ("Ruins only").
        metadata["building_ruins"] = enfusion_gen.building_ruins_summary()
        ruins_message = building_ruins_log(metadata["building_ruins"])
        if ruins_message:
            job.add_log(ruins_message, "success")
        # #334: the pipes under the ditch entrances.
        note_culverts(job, metadata, enfusion_gen.culvert_summary())
        # #375: the bridge decks.
        note_bridges(job, metadata, enfusion_gen.bridge_summary())
        # #314: the road generators written under the road splines.
        metadata["road_generators"] = enfusion_gen.road_generator_summary()
        # #589: splines expected to build with invalid segments (red fans).
        check = enfusion_gen.spline_check_summary()
        metadata["road_spline_check"] = check
        if check["splines_expected_invalid"]:
            job.add_log(
                f"{check['splines_expected_invalid']} of {check['splines_checked']} road "
                "spline(s) bend tighter than half their width: Workbench will draw red "
                "fans on them (import_manifest.json, road_spline_check)",
                "warning",
            )
        # #357: ruined base-game track on disused lines, laid with or without
        # the Railway track switch (the owner's choice).
        if isinstance(metadata.get("railways"), dict) and metadata["railways"].get("detected"):
            ruins = len(getattr(enfusion_gen, "rail_ruins", None) or [])
            metadata["railways"]["disused_ruins"] = ruins
            if ruins:
                job.add_log(
                    f"Railways: {ruins} ruined track piece(s) (base game) on the disused lines",
                    "success",
                )
        # #355 step 2: the track laid on the main lines, piece by piece.
        if rail_track and isinstance(metadata.get("railways"), dict):
            track = enfusion_gen.rail_track_block()
            metadata["railways"]["track"] = track
            if track.get("pieces"):
                metadata["railways"]["option"] = "rer_track"
                job.add_log(
                    f"Railways: {track['pieces']} Rail Enfusion Redux track "
                    f"piece(s), {track['track_km']} km on {track['lines']} main "
                    f"line(s); {track['level_crossings']['laid']} level "
                    f"crossing(s), {track['bridges']['spans_laid']} bridge span(s)"
                    + (f" bent at most {track['bridges']['max_joint_deg']:g} degrees at a joint"
                       if track['bridges'].get('max_joint_deg') else "")
                    + (f" ({track['bridges']['underpasses']} over a road or stream "
                       "under the line)" if track['bridges'].get('underpasses') else "")
                    + rail_phase3_log(track),
                    "success",
                )
                left_out = rail_track_gap_log(track)
                if left_out:
                    job.add_log(left_out, "warning")
            else:
                job.add_log(
                    "Railways: no track piece could be laid; the main lines "
                    "keep their bed and the project does not depend on Rail "
                    "Enfusion Redux",
                    "warning",
                )
        # #390: runways and taxiways built, masts, towers and boulders placed.
        metadata["landmarks"] = landmarks_block(job, enfusion_gen)
        if lm_springs_meta is not None:
            metadata["landmarks"]["lantmateriet_springs"] = lm_springs_meta
        if lm_trails_meta is not None and isinstance(metadata.get("roads"), dict):
            metadata["roads"]["lantmateriet_trails"] = lm_trails_meta
        if lm_masts_meta is not None:
            metadata["landmarks"]["lantmateriet_masts"] = lm_masts_meta
        # #481 B: hay bales on cut stubble fields.
        metadata["hay_bales"] = {
            "placed": dict(getattr(enfusion_gen, "bale_counts", None) or {}),
            **dict(getattr(enfusion_gen, "bale_stats", None) or {}),
        }
        # #566, #736: cemeteries, allotments, playgrounds and football pitches; said only when one
        # got something.
        site_counts = dict(getattr(enfusion_gen, "land_use_site_counts", None) or {})
        if site_counts:
            from services.land_use_sites import sites_summary

            metadata["land_use_sites"] = {
                "placed": site_counts,
                **dict(getattr(enfusion_gen, "land_use_site_stats", None) or {}),
            }
            summary = sites_summary(site_counts)
            if summary:
                job.add_log(f"Cemeteries, allotments, playgrounds and football pitches: {summary}", "success")
        # #490: the names on the map.
        place_block["placed"] = dict(getattr(enfusion_gen, "place_counts", None) or {})
        place_block["left_out"] = dict(getattr(enfusion_gen, "place_stats", None) or {})
        metadata["place_names"] = place_block
        place_message = place_names_log(place_block)
        if place_message:
            job.add_log(place_message, "success")
        landmarks_message = landmarks_log(metadata["landmarks"])
        if landmarks_message:
            job.add_log(landmarks_message, "success")
        # #425: the runway markings and lights laid.
        airfield = dict(getattr(enfusion_gen, "airfield_counts", None) or {})
        if airfield:
            metadata["airfield"] = airfield
            if airfield.get("runways"):
                job.add_log(
                    f"Runway furniture: {airfield.get('threshold', 0)} threshold(s) with "
                    f"keys and numbers, {airfield.get('dash', 0)} centre-line dashes, "
                    f"{airfield.get('edge_light', 0) + airfield.get('threshold_light', 0)} lights "
                    f"on {airfield['runways']} runway(s)",
                    "success",
                )
        # Importer #21: the airfield's road generators (edge band, edge lines,
        # skid marks), which Workbench builds along with roads.layer's.
        metadata["airfield_road_generators"] = list(
            getattr(enfusion_gen, "airfield_road_generators", None) or []
        )
        # #462: the edge band round the paved airfield.
        # #462: where the airfield is paved, for the colour map's alpha.
        paved_mask = getattr(enfusion_gen, "paved_mask_info", None)
        if paved_mask:
            metadata["paved_mask"] = paved_mask
        borders = dict(getattr(enfusion_gen, "runway_border_counts", None) or {})
        if borders:
            metadata["runway_borders"] = borders
            if borders.get("written"):
                job.add_log(
                    f"Airfield edge band: {borders['written']} spline(s), "
                    f"{borders.get('length_m', 0)} m round the paved ground",
                    "success",
                )
            elif borders.get("failed"):
                job.add_log("Airfield edge band was not laid (see the server log)", "warning")
        edge_lines = dict(getattr(enfusion_gen, "edge_line_counts", None) or {})
        if edge_lines:
            metadata["runway_edge_lines"] = edge_lines
            if edge_lines.get("written"):
                job.add_log(
                    f"Runway edge lines: {edge_lines['written']} white line(s), "
                    f"{edge_lines.get('length_m', 0)} m",
                    "success",
                )
        skids = dict(getattr(enfusion_gen, "skid_mark_counts", None) or {})
        if skids:
            metadata["skid_marks"] = skids
            if skids.get("written"):
                job.add_log(
                    f"Runway skid marks: {skids.get('dark', 0)} dark and "
                    f"{skids.get('light', 0)} light touchdown zone(s)",
                    "success",
                )
        # #361: the power lines written, or why none were.
        metadata["powerlines"] = powerlines_block(osm_data, job, enfusion_gen)
        power_ok, power_warn = power_lines_log(metadata["powerlines"])
        if power_ok:
            job.add_log(power_ok, "success")
        if power_warn:
            job.add_log(power_warn, "warning")
        # #569: the streams, rivers and canals given water (a RiverEntity on
        # each wet stretch), and the river areas given a Lake Generator.
        metadata["rivers"] = enfusion_gen.rivers_block()
        rivers = metadata["rivers"]
        if rivers["with_water"] or rivers["areas_with_generator"]:
            job.add_log(
                f"Rivers: {rivers['with_water']} stretch(es) of streams, rivers and canals "
                f"with water ({rivers['wet_km']:.1f} km)"
                + (
                    f", {rivers['areas_with_generator']} river area(s) with a Lake Generator"
                    if rivers["areas_with_generator"] else ""
                ),
                "success",
            )
        # #492: the lakes given water (a Lake Generator at their level).
        metadata["lakes"] = enfusion_gen.lakes_block()
        lakes = metadata["lakes"]
        if lakes["with_generator"] or lakes["without_level"]:
            job.add_log(
                f"Lakes: {lakes['with_generator']} with water (Lake Generator)"
                + (
                    f", {lakes['without_level']} too small for the heightmap to level: outline only"
                    if lakes["without_level"] else ""
                ),
                "success",
            )
        if lakes.get("rings_split"):
            # #905: a ring that turns back in x is written as pieces that
            # do not, a Lake Generator each. Lakes and river areas together.
            job.add_log(
                f"Lake Generator splines: {lakes['splines']}. "
                f"{lakes['rings_split']} lake or river-area outline(s) turn back from "
                f"west to east and are written as pieces that do not",
                "info",
            )
        # #389: the fences, walls and guard rails laid.
        metadata["barriers"] = barriers_block(osm_data, enfusion_gen)
        barriers_msg = barriers_log(metadata["barriers"])
        if barriers_msg:
            job.add_log(*barriers_msg)
        rails_msg = carriageway_rails_log(metadata["barriers"])
        if rails_msg:
            job.add_log(*rails_msg)
        # Plan 5 C: the military areas' fences, gates and objects; no block
        # on a map without one.
        military = enfusion_gen.military_block()
        if military is not None:
            metadata["military"] = military
            military_msg = military_log(military)
            if military_msg:
                job.add_log(*military_msg)
        # #765: the bar gates at the mapped road barriers; no block on a map
        # without one.
        bar_gates = enfusion_gen.bar_gates_block()
        if bar_gates is not None:
            if lm_bar_gates_meta is not None:
                bar_gates["lantmateriet"] = lm_bar_gates_meta
            metadata["bar_gates"] = bar_gates
            bar_gates_msg = bar_gates_log(bar_gates)
            if bar_gates_msg:
                job.add_log(*bar_gates_msg)
        # #893: the cliffs across the roads that leave the map. Only where
        # a road does.
        edge_barriers = enfusion_gen.edge_barriers_block()
        if edge_barriers is not None:
            metadata["edge_barriers"] = edge_barriers
            edge_barriers_msg = edge_barriers_log(edge_barriers)
            if edge_barriers_msg:
                job.add_log(*edge_barriers_msg)
        # #467: the street lights and yard lights placed.
        metadata["street_lights"] = enfusion_gen.lights_block()
        lights_msg = lights_log(metadata["street_lights"])
        if lights_msg:
            job.add_log(*lights_msg)
        # #590: the white edge posts along the major roads.
        metadata["road_delineators"] = enfusion_gen.delineators_block()
        delineators_msg = delineators_log(metadata["road_delineators"])
        if delineators_msg:
            job.add_log(*delineators_msg)
        with open(output_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        # #309: the addons the written project depends on besides the base
        # game. Known only now: a dependency is added when, and only when, a
        # pack prefab was written to a layer.
        metadata["object_pack"]["dependencies"] = enfusion_gen.object_pack_dependencies()
        # #311: the signs written to props.layer, by kind.
        metadata["road_signs"] = dict(enfusion_gen.sign_counts)
        if metadata["object_pack"]["dependencies"] or metadata["road_signs"]:
            with open(output_dir / "metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)
            for dep in metadata["object_pack"]["dependencies"]:
                uses = (
                    f"{dep['rail_pieces']} railway track piece(s) use it"
                    if dep.get("rail_pieces") else
                    f"{dep['buildings']} building(s)"
                    + (f", {dep['objects']} other object(s)" if dep.get("objects") else "")
                    + f" and {dep.get('signs', 0)} road sign(s) use it"
                )
                job.add_log(
                    f"The project depends on the Workshop addon {dep['name']} "
                    f"({dep['addon_guid']}, measured on version "
                    f"{dep['measured_version']}): {uses}. Workbench will not open "
                    f"the project without it.",
                    "warning",
                )

        # Emit surface_assignments.json sidecar (Atlas 2 / v1.4.0).
        # Maps every emitted spline name to the surface mask it is expected
        # to ride on. The Setup Guide references this file; an automation /
        # future surface-painting tool can read it to attach masks to the
        # right entities without re-deriving the mapping.
        import json as _json
        surface_assignments_path = output_dir / "surface_assignments.json"
        with open(surface_assignments_path, "w", encoding="utf-8") as _sa:
            _json.dump(
                build_surface_assignments(enfusion_gen, metadata),
                _sa,
                indent=2,
                ensure_ascii=False,
            )
        job.add_log(
            f"Wrote surface_assignments.json "
            f"({len(enfusion_gen.surface_assignments)} spline→surface mappings)",
            "success",
        )

        # Emit import_manifest.json — the machine-readable form of everything
        # SETUP_GUIDE.md tells a human. Written after generate_all so the road
        # spline list reflects what actually reached roads.layer (splines get
        # skipped, clipped and chunked), and from the same `metadata` the
        # guide is rendered from so the two cannot disagree.
        from config.enfusion import IMPORT_MANIFEST_SCHEMA_VERSION
        from services.import_manifest import write_import_manifest

        manifest_path = await asyncio.to_thread(
            write_import_manifest,
            output_dir,
            sanitized_name,
            metadata,
            enfusion_gen.road_splines,
            enfusion_gen.forest_splines,
        )
        if manifest_path:
            job.add_log(
                f"Wrote import_manifest.json "
                f"({len(enfusion_gen.road_splines)} road spline(s), "
                f"{len(enfusion_gen.forest_splines)} forest spline(s), schema v"
                f"{IMPORT_MANIFEST_SCHEMA_VERSION})",
                "success",
            )
        else:
            # Non-fatal: the map is complete and usable without it.
            job.add_log(
                "import_manifest.json could not be written — the map is "
                "unaffected, follow SETUP_GUIDE.md as usual",
                "warning",
            )

        job.progress = 92
        job.add_log(
            f"Generated {len(enfusion_files)} Enfusion project files (addon.gproj, world, layers, mission)",
            "success"
        )
        job.steps_completed.append({
            "step": "enfusion_project",
            "map_name": sanitized_name,
            "files_created": len(enfusion_files),
            "bootstrap_entities": 12,
            "ambient_prefab": enfusion_gen.ambient_prefab,
            "surface_assignments": len(enfusion_gen.surface_assignments),
        })

        # Step 12: Generate SETUP_GUIDE.md (92% -> 93%)
        job.current_step = "Generating setup guide..."
        job.progress = 92
        logger.info(f"[{job.job_id}] Step 12: Setup guide generation")

        from services.setup_guide_generator import SetupGuideGenerator

        guide_gen = SetupGuideGenerator(sanitized_name, metadata)
        await asyncio.to_thread(guide_gen.generate, output_dir)
        job.add_log("Generated comprehensive SETUP_GUIDE.md", "success")
        job.steps_completed.append({
            "step": "setup_guide",
        })

        # Step 13: Organize export and create ZIP (93% -> 95%)
        job.current_step = "Organizing export and creating ZIP..."
        job.progress = 93
        logger.info(f"[{job.job_id}] Step 13: Export packaging")
        job.add_log("Organizing files into Enfusion project structure...")

        from services.export_service import organize_export_structure
        await asyncio.to_thread(
            organize_export_structure, output_dir, sanitized_name, job=job
        )

        job.progress = 95
        job.add_log("Creating ZIP archive...")
        zip_file = OUTPUT_DIR / f"map_{job.job_id}.zip"

        # Write ZIP with {sanitized_name}/ as top-level folder so the user
        # can copy that named folder straight into their addons directory,
        # matching the SETUP_GUIDE "Copy the {map_name}/ folder" instruction.
        raw_bytes = await asyncio.to_thread(
            _write_zip_archive, output_dir, zip_file, sanitized_name, job.job_id, job,
        )

        packed = zip_file.stat().st_size
        ratio = (100.0 - packed / raw_bytes * 100.0) if raw_bytes else 0.0
        logger.info(
            f"[{job.job_id}] ZIP written: {packed / (1024 * 1024):.1f} MB "
            f"({ratio:.0f}% smaller than the {raw_bytes / (1024 * 1024):.1f} MB "
            f"source tree)"
        )

        if not zip_file.exists():
            raise RuntimeError("ZIP file was not created successfully")

        job.add_log(f"ZIP file created: {zip_file.stat().st_size / (1024*1024):.1f} MB", "success")
        job.steps_completed.append({
            "step": "export_organized",
        })

        # Done
        job.raise_if_cancelled()  # last place to stop; after this the job is complete
        job.progress = 100
        job.status = "completed"
        job.current_step = "Generation complete!"
        job.completed_at = datetime.utcnow().isoformat()
        job.result = {
            "output_dir": str(output_dir),
            "zip_file": f"map_{job.job_id}.zip",
            "metadata": metadata,
            "files": [f.name for f in output_dir.iterdir() if f.is_file()],
        }

        job.close_timing()
        total = sum(t["seconds"] for t in job.step_timings)
        logger.info(
            f"[{job.job_id}] Generation complete in {total:.1f}s. "
            f"Slowest steps: {job.timing_summary()}. Output: {output_dir}"
        )
        memory = job.memory_summary()
        if memory:
            logger.info(f"[{job.job_id}] Memory peaks: {memory}")
            job.add_log(f"Highest memory peaks: {memory}", "info")
        job.add_log(
            f"Finished in {total / 60:.1f} min — slowest steps: "
            f"{job.timing_summary()}",
            "info",
        )
        if job.degradations:
            job.add_log(
                f"Map generation finished with {len(job.degradations)} "
                f"problem(s): " + "; ".join(d["title"] for d in job.degradations),
                "warning",
            )
        else:
            job.add_log("Map generation completed successfully!", "success")

    except Exception as e:
        logger.exception(f"[{job.job_id}] Generation failed: {e}")
        job.status = "failed"
        job.current_step = f"Error: {str(e)}"
        job.close_timing()
        job.errors.append(str(e))
    finally:
        await memory_hold.aclose()
        current_job_var.reset(job_token)
