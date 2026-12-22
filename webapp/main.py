"""
Arma Reforger Base Map Generator - Web Application

FastAPI backend that serves the web UI and handles map generation requests.
Uses open GIS APIs (OpenTopography, Overpass/OSM, Kartverket, etc.) to
fetch elevation, road, water, forest, and building data for any selected area.
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, BackgroundTasks, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import OUTPUT_DIR
from config.enfusion import APP_VERSION
from middleware.session import SessionMiddleware
from middleware.security import SecurityHeadersMiddleware
from middleware.rate_limit import RateLimitMiddleware
from services.validators import validate_job_id, validate_image_type, validate_polygon
from services.utils.parallel import configure_gdal_threading

# Configure logging. LOG_LEVEL raises or lowers the detail in BOTH
# `docker compose logs` and the browser Activity Log — they are fed from the
# same records, so they can't drift apart. DEBUG adds per-tile / per-feature
# tracing that is useful when diagnosing a specific map but far too noisy for
# normal use.
_LOG_LEVEL_NAME = os.getenv("LOG_LEVEL", "INFO").upper()
_LOG_LEVEL = getattr(logging, _LOG_LEVEL_NAME, logging.INFO)
if not isinstance(_LOG_LEVEL, int):  # e.g. LOG_LEVEL=BANANA
    _LOG_LEVEL = logging.INFO
logging.basicConfig(
    level=_LOG_LEVEL,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("main")

# Tee app log records into the active job's activity log so the frontend
# panel mirrors `docker compose logs -f`.
from services.job_log_handler import install_job_log_handler

install_job_log_handler(level=_LOG_LEVEL)

# httpx logs every request URL at INFO; mask keys sent as query parameters
# (Datafordeleren apikey, NLS api-key, OpenTopography API_Key) so they never
# reach `docker compose logs`.
from services.utils.redact import install_url_redaction

install_url_redaction()

# Enable multi-threaded GDAL for rasterio.warp.reproject operations
configure_gdal_threading()

# ===========================================================================
# Application version
# ===========================================================================
# APP_VERSION is imported from config.enfusion (single source of truth).
# Bump it there — the value is reused for cache busting here AND stamped
# into every generated Enfusion file header (issue #99).

# ===========================================================================
# FastAPI app
# ===========================================================================

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """
    Application startup tasks.

    Clears any hanging sessions from previous runs to ensure a clean state,
    deletes job output past retention, and starts the periodic orphan sweep.
    """
    from services.session_service import clear_all_sessions

    logger.info(f"==================================================")
    logger.info(f"  Arma Reforger Base Map Generator NG  v{APP_VERSION}")
    logger.info(f"==================================================")
    cleared_count = clear_all_sessions()
    logger.info(f"Startup cleanup: cleared {cleared_count} hanging sessions")

    # #687: jobs the previous process was still running when it died.
    from services.job_markers import collect_interrupted

    collect_interrupted(OUTPUT_DIR)

    # Job output whose cleanup timer died with the previous process (#282).
    from services.output_cleanup import startup_sweep, periodic_sweep

    await startup_sweep(OUTPUT_DIR)
    sweeper = asyncio.create_task(periodic_sweep(OUTPUT_DIR))
    try:
        yield
    finally:
        sweeper.cancel()


app = FastAPI(
    title="Arma Reforger Base Map Generator",
    description="Generate base maps for Arma Reforger from real-world open GIS data",
    version=APP_VERSION,
    lifespan=lifespan,
)

# ===========================================================================
# Middleware (order matters - first added = outermost)
# ===========================================================================

# CORS configuration
# Configure allowed origins from environment or use defaults
CORS_ORIGINS = os.environ.get(
    "CORS_ORIGINS",
    "http://localhost:8080,http://127.0.0.1:8080",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Security headers
app.add_middleware(SecurityHeadersMiddleware)

# Rate limiting
app.add_middleware(RateLimitMiddleware)

# Session management (innermost - runs first on request)
app.add_middleware(SessionMiddleware)

# ===========================================================================
# Cleanup scheduler
# ===========================================================================

# Retention timers and OUTPUT_DIR sweeps live in services.output_cleanup (#282).
# The names are re-exported here for the endpoints below.
from services.output_cleanup import (  # noqa: E402
    FILE_RETENTION_MINUTES,
    scheduled_cleanups,
    _cleanups_lock,
    schedule_cleanup,
)


# ===========================================================================
# Helper functions
# ===========================================================================


def get_session_job(request: Request, job_id: str):
    """
    Get a job and verify session ownership.

    Args:
        request: The incoming request (must have session in state)
        job_id: The job ID to retrieve

    Returns:
        The MapGenerationJob if found and owned by session

    Raises:
        HTTPException: If job not found or not owned by session
    """
    from services.map_generator import get_job

    # Validate job ID format
    validate_job_id(job_id)

    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job not found")

    # Verify session ownership
    session = request.state.session
    if job.session_id != session.session_id:
        logger.warning(
            f"Access denied: session {session.session_id[:8]}... "
            f"tried to access job {job_id[:8]}... owned by {job.session_id[:8]}..."
        )
        raise HTTPException(status_code=403, detail="Access denied")

    return job


# ===========================================================================
# Request/Response models
# ===========================================================================


class DetectCountriesRequest(BaseModel):
    polygon: list[list[float]]  # [[lng, lat], ...]


class GenerateRequest(BaseModel):
    polygon: list[list[float]]  # [[lng, lat], ...]
    options: dict = {}
    map_name: Optional[str] = ""  # Enfusion project name (letters, numbers, underscores)


# ===========================================================================
# Routes - Pages
# ===========================================================================


@app.get("/")
async def index():
    """Serve the main web application page with cache-busting version."""
    # Read the HTML file and inject the version for cache busting
    with open("static/index.html", "r", encoding="utf-8") as f:
        html_content = f.read()

    # Replace static file URLs with versioned URLs
    html_content = html_content.replace(
        'href="/static/css/style.css"',
        f'href="/static/css/style.css?v={APP_VERSION}"'
    )
    html_content = html_content.replace(
        'src="/static/js/app.js"',
        f'src="/static/js/app.js?v={APP_VERSION}"'
    )
    # Browsers cache icons hard; version them like the CSS and JS.
    for icon in ("/static/favicon.ico", "/static/favicon.svg",
                 "/static/images/apple-touch-icon.png"):
        html_content = html_content.replace(
            f'href="{icon}"', f'href="{icon}?v={APP_VERSION}"'
        )

    from fastapi.responses import HTMLResponse
    return HTMLResponse(content=html_content, headers={
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma": "no-cache",
        "Expires": "0"
    })


@app.get("/favicon.ico")
async def favicon():
    """Serve the favicon."""
    favicon_path = Path("static/favicon.ico")
    if favicon_path.exists():
        return FileResponse("static/favicon.ico", media_type="image/x-icon")
    # Return a 204 No Content if favicon doesn't exist to avoid 404 errors
    from fastapi.responses import Response

    return Response(status_code=204)


@app.get("/static/js/app.js")
async def serve_app_js():
    """Serve JavaScript with no-cache headers to prevent stale cached versions."""
    return FileResponse(
        "static/js/app.js",
        media_type="application/javascript",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0"
        }
    )


@app.get("/static/css/style.css")
async def serve_style_css():
    """Serve CSS with no-cache headers to prevent stale cached versions."""
    return FileResponse(
        "static/css/style.css",
        media_type="text/css",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0"
        }
    )


# ===========================================================================
# Routes - API
# ===========================================================================


def _derive_terrain_preview(polygon, crs) -> dict:
    """Authoritative terrain grid for a drawn polygon.

    Same code the pipeline uses, so the number in the sidebar is the number in
    the ZIP.
    """
    from config.terrain import DEFAULT_GRID_CELL_SIZE, TERRAIN_TILE_FACES
    from services.coordinate_transformer import CoordinateTransformer
    from services.map_generator import derive_terrain_grid_projected

    lngs = [c[0] for c in polygon]
    lats = [c[1] for c in polygon]
    bbox = {
        "west": min(lngs), "east": max(lngs),
        "south": min(lats), "north": max(lats),
    }
    transformer = CoordinateTransformer(bbox=bbox, crs=crs or "EPSG:4326")
    faces_x, faces_z = derive_terrain_grid_projected(
        transformer, DEFAULT_GRID_CELL_SIZE
    )
    return {
        "faces_x": faces_x,
        "faces_z": faces_z,
        "tiles_x": faces_x // TERRAIN_TILE_FACES,
        "tiles_z": faces_z // TERRAIN_TILE_FACES,
        "size_x_m": faces_x * DEFAULT_GRID_CELL_SIZE,
        "size_z_m": faces_z * DEFAULT_GRID_CELL_SIZE,
        "heightmap_px_x": faces_x + 1,
        "heightmap_px_z": faces_z + 1,
        "cell_size_m": DEFAULT_GRID_CELL_SIZE,
        "crs": crs,
        "projected_width_m": round(transformer.projected_width, 1),
        "projected_depth_m": round(transformer.projected_depth, 1),
    }


@app.post("/api/detect-countries")
async def detect_countries(request_body: DetectCountriesRequest):
    """
    Detect which countries a polygon covers.
    Uses Nominatim reverse geocoding with bounding box pre-filtering.
    """
    from services.country_detector import detect_countries as _detect

    try:
        # Validate polygon
        validate_polygon(request_body.polygon)
        result = await _detect(request_body.polygon)

        # The terrain grid is derived from the drawn area's extent in the
        # detected CRS's metres, which the browser cannot compute (issue #203).
        # Return it here so the sidebar shows the grid that will actually be
        # generated instead of a spherical estimate of it — the browser and the
        # pipeline must never disagree about the terrain size (issue #197).
        try:
            result["terrain"] = _derive_terrain_preview(
                request_body.polygon, result.get("crs")
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Terrain preview unavailable: {exc}")

        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Country detection failed: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": f"Country detection failed: {str(e)}"},
        )


@app.post("/api/analyze")
async def analyze_area(request_body: DetectCountriesRequest):
    """
    Analyze a polygon area: detect countries and return available data sources.
    """
    from services.country_detector import (
        detect_countries as _detect,
        get_data_sources_for_country,
    )

    try:
        # Validate polygon
        validate_polygon(request_body.polygon)
        result = await _detect(request_body.polygon)
        sources = {}
        for cc in result.get("countries", []):
            sources[cc] = get_data_sources_for_country(cc)
        result["data_sources"] = sources
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Area analysis failed: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": f"Area analysis failed: {str(e)}"},
        )


@app.get("/api/osm/local-status")
async def get_local_overpass_status():
    """Report the optional local Overpass sidecar's state for the UI.

    Always 200 — "no sidecar configured" is the normal answer, not an error.
    """
    from services.overpass_local import get_local_status

    try:
        return JSONResponse(content=await get_local_status())
    except Exception as e:
        logger.warning(f"Local Overpass status check failed: {type(e).__name__}: {e}")
        return JSONResponse(
            content={"state": "unknown", "enabled": True, "message": str(e)}
        )


@app.get("/api/data-sources")
async def get_data_sources():
    """Return status of all available data sources."""
    from config import ELEVATION_CONFIGS, COUNTRY_NAMES

    sources = {
        "global": {
            "overpass_api": {
                "status": "available",
                "description": "OpenStreetMap via Overpass API",
            },
            "opentopography_cop30": {
                "status": "available",
                "description": "Copernicus DEM 30m (OpenTopography)",
            },
            "sentinel2_cloudless": {
                "status": "available",
                "description": "Sentinel-2 Cloudless (EOX)",
            },
        },
        "countries": {},
    }

    for code, cfg in ELEVATION_CONFIGS.items():
        status = "available"
        note = ""
        if cfg.auth_type == "none":
            status = "available"
        elif cfg.auth_type in ("token", "api_key"):
            if os.environ.get(cfg.auth_env_var, ""):
                status = "configured"
            else:
                status = "api_key_required"
                note = f"Set {cfg.auth_env_var}"
        elif cfg.auth_type == "oauth2":
            status = "not_implemented"
            note = "OAuth2 not yet supported"

        sources["countries"][code] = {
            "name": COUNTRY_NAMES.get(code, cfg.name),
            "elevation_source": cfg.name,
            "resolution_m": cfg.resolution_m,
            "status": status,
            "note": note,
        }

    return sources


@app.post("/api/generate")
async def start_generation(
    request: Request, request_body: GenerateRequest, background_tasks: BackgroundTasks
):
    """
    Start a map generation job.

    Validates the polygon, creates a job, and starts background processing.
    Returns immediately with a job ID and access token for polling/downloading.
    """
    from services.map_generator import create_job, run_generation
    from services.session_service import generate_access_token

    # Validate polygon
    validate_polygon(request_body.polygon)

    # Get session from request state
    session = request.state.session

    # #731: one map at a time per session, queued or running. The answer
    # names the job, so a page that was reloaded can pick it up again.
    from services.map_generator import get_job

    for owned_id in list(session.job_ids):
        owned = get_job(owned_id)
        if owned is not None and owned.status in ("pending", "running"):
            # The rate limiter counted this request; nothing was started.
            limiter = getattr(request.state, "rate_limiter", None)
            if limiter is not None:
                limiter.generate_refund_for(request)()
            return JSONResponse(
                status_code=409,
                content={
                    "detail": (
                        "You already have a map in the queue or being generated. "
                        "Wait for it to finish, or stop it, before starting another."
                    ),
                    "job_id": owned.job_id,
                    "access_token": generate_access_token(owned.job_id, session.session_id),
                    "status": owned.status,
                },
            )

    # Merge map_name into options so the pipeline can access it
    generation_options = dict(request_body.options)
    if request_body.map_name:
        # Sanitize: only allow alphanumerics and underscores, max 32 chars
        import re
        sanitized = re.sub(r'[^A-Za-z0-9_]', '', request_body.map_name)[:32]
        if sanitized:
            generation_options["map_name"] = sanitized

    # Create and start job (with session association)
    job = create_job(request_body.polygon, generation_options, session.session_id)

    # Register job with session
    session.add_job(job.job_id)

    # Generate access token for this job (for downloads without cookies)
    access_token = generate_access_token(job.job_id, session.session_id)

    map_label = generation_options.get("map_name", "auto")
    logger.info(
        f"Created job {job.job_id[:8]}... for polygon with {len(request_body.polygon)} vertices "
        f"(map_name={map_label})"
    )

    # Run generation in background
    # Note: We don't schedule cleanup here anymore - it's now scheduled
    # when generation completes to give users the full retention time
    background_tasks.add_task(run_generation, job)

    return {
        "job_id": job.job_id,
        "access_token": access_token,
        "status": "pending",
        "message": "Generation queued",
    }


@app.get("/status/{job_id}")
async def get_job_status_public(job_id: str, since: int = 0):
    """
    Get the current status and progress of a generation job (PUBLIC endpoint).

    This endpoint is accessible via Cloudflare tunnel and does NOT require
    authentication. It's used for polling job progress from the frontend.

    The optional `since` query parameter is the index of the next log entry
    the client wants. The response slices `logs` to entries from that index
    forward and reports `logs_total` so the client can advance its cursor.
    This keeps poll payloads small under fast polling and long log streams.

    Cache-Control: no-store is critical. Without it, Cloudflare/CDN/browser
    layers can cache the JSON response per (job_id, since) tuple. When the
    cursor stops advancing because no new logs arrived yet, every subsequent
    poll hits the same URL and gets a cached "no new logs" response — the
    cursor never advances, and the activity log appears frozen even though
    job.logs is growing in memory. Forcing no-store guarantees fresh polls.
    """
    from services.map_generator import get_job

    # Validate job ID format
    validate_job_id(job_id)

    job = get_job(job_id)
    if not job:
        # #687: a job the previous server process was running when it died.
        from services.job_markers import interrupted_job, interrupted_message

        lost = interrupted_job(job_id)
        if lost is not None:
            return JSONResponse(
                status_code=410,
                content={
                    "detail": interrupted_message(lost),
                    "interrupted": {
                        "step": lost.get("step"),
                        "progress": lost.get("progress"),
                        "size_km": lost.get("size_km"),
                    },
                },
                headers={"Cache-Control": "no-store"},
            )
        raise HTTPException(status_code=404, detail="Job not found")

    job.touch()  # #731: a queued job nobody asks about leaves the queue
    job_data = job.to_dict()

    logs = job_data.get("logs") or []
    total = len(logs)
    if since < 0:
        since = 0
    if since > total:
        since = total
    job_data["logs"] = logs[since:]
    job_data["logs_total"] = total
    job_data["logs_since"] = since

    # Add retention information if cleanup is scheduled
    with _cleanups_lock:
        if job_id in scheduled_cleanups:
            cleanup_time = scheduled_cleanups[job_id]
            time_remaining = (cleanup_time - datetime.now()).total_seconds() / 60
            job_data["retention"] = {
                "cleanup_scheduled": True,
                "cleanup_time": cleanup_time.isoformat(),
                "minutes_remaining": max(0, int(time_remaining)),
            }

    return JSONResponse(
        content=job_data,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
            # Cloudflare-specific bypass: skip the edge cache entirely.
            "CDN-Cache-Control": "no-store",
            "Cloudflare-CDN-Cache-Control": "no-store",
        },
    )


@app.get("/api/job/{job_id}")
async def get_job_status_protected(request: Request, job_id: str):
    """
    Get the current status and progress of a generation job (PROTECTED endpoint).

    This endpoint requires session cookie authentication.
    NOT accessible via Cloudflare tunnel (blocked for security).
    """
    # Verify session ownership
    job = get_session_job(request, job_id)

    job.touch()  # #731
    job_data = job.to_dict()

    # Add retention information if cleanup is scheduled
    with _cleanups_lock:
        if job_id in scheduled_cleanups:
            cleanup_time = scheduled_cleanups[job_id]
            time_remaining = (cleanup_time - datetime.now()).total_seconds() / 60
            job_data["retention"] = {
                "cleanup_scheduled": True,
                "cleanup_time": cleanup_time.isoformat(),
                "minutes_remaining": max(0, int(time_remaining)),
            }

    return job_data


@app.get("/download/{job_id}")
async def download_result(request: Request, job_id: str, token: Optional[str] = None):
    """
    Download the generated map package as a ZIP file (PUBLIC endpoint).

    Supports two authentication methods:
    1. Session cookie (for same-browser downloads)
    2. Access token via query parameter (for Cloudflare tunnel access)

    This endpoint is accessible via Cloudflare tunnel when using token authentication.
    """
    from services.export_service import get_output_zip
    from services.map_generator import get_job, mark_download_active, mark_download_complete
    from services.session_service import verify_access_token

    # Validate job ID format
    validate_job_id(job_id)

    # Check if job exists
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Verify authorization via session cookie OR access token
    authorized = False
    auth_method = None

    # Try session cookie first (if available)
    if request.state.session and request.state.session.owns_job(job_id):
        authorized = True
        auth_method = "session"
        logger.debug(f"Download authorized via session for job {job_id[:8]}...")

    # Try access token if session didn't work
    if not authorized and token:
        if verify_access_token(token, job_id):
            authorized = True
            auth_method = "token"
            logger.debug(f"Download authorized via token for job {job_id[:8]}...")

    if not authorized:
        logger.warning(f"Download unauthorized for job {job_id[:8]}...")
        raise HTTPException(
            status_code=403,
            detail="Access denied. Provide a valid session cookie or access token.",
        )

    # Mark download as active to prevent cleanup
    mark_download_active(job_id)

    try:
        zip_path = get_output_zip(job_id, OUTPUT_DIR)
        if not zip_path:
            mark_download_complete(job_id)
            raise HTTPException(
                status_code=404,
                detail="Output file not found. Generation may still be in progress.",
            )

        # Calculate retention time remaining
        retention_msg = (
            f"This file will be automatically deleted {FILE_RETENTION_MINUTES} minutes after generation."
        )
        with _cleanups_lock:
            if job_id in scheduled_cleanups:
                cleanup_time = scheduled_cleanups[job_id]
                time_remaining = (cleanup_time - datetime.now()).total_seconds() / 60
                if time_remaining > 0:
                    retention_msg = f"This file will be automatically deleted in approximately {int(time_remaining)} minutes."

        logger.info(f"Download started for job {job_id[:8]}... via {auth_method}")

        # Use the map name as the download filename so the user sees e.g.
        # "SE_59N_18E.zip" rather than a random job-ID string.
        raw_map_name = (job.result or {}).get("metadata", {}).get("map_name", "")
        if raw_map_name:
            from services.enfusion_project_generator import sanitize_project_name as _san
            download_name = f"{_san(raw_map_name)}.zip"
        else:
            download_name = f"arma_reforger_map_{job_id[:8]}.zip"

        return FileResponse(
            path=str(zip_path),
            media_type="application/zip",
            filename=download_name,
            headers={
                "X-File-Retention": retention_msg,
            },
            background=BackgroundTasks().add_task(mark_download_complete, job_id),
        )
    except HTTPException:
        mark_download_complete(job_id)
        raise
    except Exception as e:
        mark_download_complete(job_id)
        logger.error(f"Download failed for job {job_id[:8]}...: {e}")
        raise HTTPException(status_code=500, detail="Download failed")


@app.get("/job/{job_id}")
async def download_result_legacy(request: Request, job_id: str):
    """
    Legacy download endpoint for backward compatibility.

    Redirects to /download/{job_id} with session-based authentication.
    """
    # Verify session ownership
    job = get_session_job(request, job_id)

    # Redirect to new endpoint
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url=f"/download/{job_id}", status_code=307)


@app.get("/api/job/{job_id}/preview/{image_type}")
async def get_preview(request: Request, job_id: str, image_type: str):
    """
    Get a preview image (heightmap or surface) for a completed job.

    Requires session ownership verification for proper multi-user isolation.
    """
    from services.export_service import get_preview_image

    # Verify session ownership
    job = get_session_job(request, job_id)

    # Validate image type
    image_type = validate_image_type(image_type)

    image_path = get_preview_image(job_id, OUTPUT_DIR, image_type)
    if not image_path:
        raise HTTPException(status_code=404, detail="Preview image not found")
    return FileResponse(path=str(image_path), media_type="image/png")


@app.get("/api/job/{job_id}/files")
async def list_job_files(request: Request, job_id: str):
    """
    List all output files for a job.

    Requires session ownership verification for proper multi-user isolation.
    """
    from services.export_service import list_job_files as _list

    # Verify session ownership
    job = get_session_job(request, job_id)

    files = _list(job_id, OUTPUT_DIR)
    if not files:
        raise HTTPException(status_code=404, detail="Job output not found")
    return {"files": files}


@app.post("/api/job/{job_id}/cancel")
async def cancel_job(request: Request, job_id: str):
    """
    Stop a running generation (#645). Owner only (session cookie).

    Sets a flag and returns at once; the pipeline stops at its next step
    boundary, removes the job's files and ends as "cancelled". The caller
    keeps polling /status until then. Idempotent, and a no-op on a job that
    has already ended: the answer is then just the job's current status.
    The /api/generate rate-limit slot is handed back once the job has
    stopped, and not if it completes or fails first.
    """
    from services.map_generator import request_cancel

    job = get_session_job(request, job_id)

    # A stopped generation does not count against the hourly limit. The slot
    # is handed back when the job has reached "cancelled", not at the click:
    # until then the old job is still running.
    limiter = getattr(request.state, "rate_limiter", None)
    refund = limiter.generate_refund_for(request) if limiter is not None else None
    request_cancel(job, on_cancelled=refund)

    return {
        "job_id": job.job_id,
        "status": job.status,
        "cancel_requested": job.cancel_requested,
    }


@app.delete("/api/job/{job_id}")
async def delete_job(request: Request, job_id: str):
    """Clean up job output files."""
    from services.export_service import cleanup_job

    # Verify session ownership
    job = get_session_job(request, job_id)

    cleanup_job(job_id, OUTPUT_DIR)

    # Remove from session's job list
    session = request.state.session
    session.remove_job(job_id)

    return {"message": f"Job cleaned up"}


# ===========================================================================
# Health check
# ===========================================================================


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    from services.session_service import get_session_stats

    return {
        "status": "healthy",
        "service": "Arma Reforger Base Map Generator",
        "version": APP_VERSION,
        "sessions": get_session_stats(),
    }


# ===========================================================================
# Static files
# ===========================================================================
# Mount static files directory for serving images and other assets
# This is placed AFTER explicit routes so that /static/js/app.js and
# /static/css/style.css routes with no-cache headers take precedence
app.mount("/static", StaticFiles(directory="static"), name="static")
