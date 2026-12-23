"""Health and freshness reporting for the optional Overpass sidecar.

The sidecar imports a multi-gigabyte extract on first boot and re-imports
whenever its configured region changes, which takes long enough that the web
UI has to be able to say "it's still building" rather than just failing over
in silence. This module answers three questions:

* Is the sidecar reachable and serving queries yet?
* Does the extract it holds match what the configuration now asks for?
* Has its diff loop stalled?

Nothing here is on the generation hot path — a broken or absent sidecar
degrades to the public mirror pool, which is the normal configuration.
"""

from __future__ import annotations

import logging
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx

from config.overpass_local import (
    LOCAL_SLOTS,
    _env_marker_path,
    local_stale_after_hours,
    LocalOverpassConfigError,
    is_merged,
    local_countries,
    local_enabled,
    local_only,
    local_region,
    local_extract_size_gb,
    local_url,
    refresh_days,
)

logger = logging.getLogger(__name__)

# The sidecar is a container away on a private network, so it should answer in
# single-digit milliseconds. A long wait means it is still importing, not that
# it is slow — and this runs once per generation, so it must not linger.
_STATUS_TIMEOUT = 3.0

# The probe asks for a random node, never a fixed one. Overpass's dispatcher
# rejects a query identical to one it believes is still running from the same
# client IP (`duplicate_query`), and a reader that dies without releasing its
# slot keeps that belief alive until the dispatcher restarts. With a fixed probe
# that turned a healthy sidecar into "still importing" for most generations.
def probe_query() -> str:
    return f"[out:json][timeout:10];node({random.randint(1, 2**31)});out ids;"


def overpass_error(text: str) -> Optional[str]:
    """The error line of an Overpass HTML error page, if that is what this is.

    Overpass answers runtime errors with HTTP 200 and an HTML body even for
    [out:json], so a decode failure alone does not mean "not up yet".
    """
    match = re.search(r"Error</strong>:\s*([^<]+)", text or "")
    return match.group(1).strip() if match else None


def _meanwhile() -> str:
    """What maps do while the sidecar cannot answer (#779)."""
    if local_only():
        return "Maps are made without OpenStreetMap data meanwhile (OVERPASS_LOCAL_ONLY)."
    return "Public mirrors are being used meanwhile."


def _parse_timestamp(value: str) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(value.rstrip("Z")).replace(tzinfo=timezone.utc)
    except (ValueError, AttributeError):
        return None


async def get_local_status() -> dict:
    """Describe the sidecar for the UI and the Activity Log.

    Returns a dict that is always safe to serialise, with `state` one of:

    * `disabled`    — no sidecar configured; the normal setup
    * `misconfigured` — configuration cannot resolve to one extract
    * `importing`   — configured but not answering queries yet
    * `ready`       — serving, data fresh
    * `stale`       — serving, but the diff loop looks stuck
    * `restart_required` — serving an extract the config no longer asks for
    """
    if not local_enabled():
        return {"state": "disabled", "enabled": False}

    try:
        region = local_region()
        countries = local_countries()
        merged = is_merged()
    except LocalOverpassConfigError as e:
        return {
            "state": "misconfigured",
            "enabled": True,
            "message": str(e),
        }

    # A merged sidecar's region is every extract path joined with "+", far too
    # long for the banner: name it by its country codes instead.
    label = ", ".join(countries) if merged else region

    status = {
        "state": "importing",
        "enabled": True,
        "region": region,
        "label": label,
        "countries": countries,
        "extract_size_gb": local_extract_size_gb(),
        "merged": merged,
        "local_only": local_only(),
        "url": local_url(),
    }

    try:
        async with httpx.AsyncClient(timeout=_STATUS_TIMEOUT) as client:
            resp = await client.post(
                local_url(),
                data={"data": probe_query()},
                headers={"User-Agent": "ArmaReforgerMapGenerator/1.0"},
            )
        if resp.status_code != 200:
            status["message"] = (
                f"Sidecar answered HTTP {resp.status_code} — still importing "
                f"the {label} extract, or the import failed."
            )
            return status
        error = overpass_error(resp.text)
        if error:
            status["message"] = (
                f"Sidecar answered with an Overpass error ({error}). "
                f"{_meanwhile()}"
            )
            return status
        payload = resp.json()
    except Exception as e:
        # Unreachable is the expected state during the initial import, which
        # can run for hours — so this is informational, not an error.
        status["message"] = (
            f"Sidecar not answering yet ({type(e).__name__}) — importing the "
            f"{label} extract. {_meanwhile()}"
        )
        return status

    timestamp = payload.get("osm3s", {}).get("timestamp_osm_base", "")
    data_time = _parse_timestamp(timestamp)
    status["data_timestamp"] = timestamp

    # The sidecar reports which extract it actually built, so a config change
    # that has not been applied yet is visible rather than silently ignored.
    served_region = _read_served_region()
    if served_region:
        status["served_region"] = served_region
        if served_region != region:
            status["state"] = "restart_required"
            status["message"] = (
                f"Sidecar is serving the '{served_region}' extract but the "
                f"configuration now asks for '{region}'. Restart the sidecar "
                f"to re-import: docker compose --profile local-osm up -d "
                f"--force-recreate overpass-local"
            )
            return status

    if data_time is not None:
        age_hours = (datetime.now(timezone.utc) - data_time).total_seconds() / 3600
        status["data_age_hours"] = round(age_hours, 1)
        if age_hours > local_stale_after_hours():
            status["state"] = "stale"
            if merged:
                status["message"] = (
                    f"Sidecar data is {age_hours / 24:.1f} days old. A merged "
                    f"sidecar ({len(countries)} countries) gets no diffs and is "
                    f"rebuilt every {refresh_days()} days when it starts. To "
                    f"rebuild now: docker compose --profile local-osm stop "
                    f"overpass-local, then docker compose --profile local-osm "
                    f"up -d."
                )
                return status
            status["message"] = (
                f"Sidecar data is {age_hours / 24:.1f} days old, past the "
                f"{local_stale_after_hours() / 24:.1f}-day threshold — the "
                f"update loop may be stuck. Check "
                f"`docker compose logs overpass-local`."
            )
            return status

    status["state"] = "ready"
    status["slots"] = LOCAL_SLOTS
    status["message"] = f"Local Overpass ready ({label}, data {timestamp})."
    return status


def _read_served_region() -> Optional[str]:
    """Read the region marker the sidecar's init step wrote.

    Shared through a small named volume rather than the sidecar's HTTP root,
    because the Overpass image serves `/api/*` through FastCGI and does not
    serve static files. Absent marker is treated as "unknown" rather than
    "mismatched", so it can never block a generation.
    """
    try:
        path = Path(_env_marker_path())
        if path.is_file():
            return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        pass
    return None


async def local_endpoint_if_ready() -> Optional[dict]:
    """The sidecar as a pool endpoint, or None if it isn't usable right now.

    Called once per generation. Returning None simply leaves the public pool
    untouched, which is what makes the whole feature optional.
    """
    if not local_enabled():
        return None

    status = await get_local_status()
    if status["state"] not in ("ready", "stale"):
        if status["state"] != "disabled":
            logger.info(
                f"Local Overpass not in use: {status.get('message', status['state'])}"
            )
        return None

    return {
        "url": local_url(),
        "label": "Local Overpass",
        "slots": LOCAL_SLOTS,
        "local": True,
    }
