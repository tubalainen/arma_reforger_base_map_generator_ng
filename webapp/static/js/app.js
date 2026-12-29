/**
 * Arma Reforger Base Map Generator - Frontend Application
 *
 * Interactive map with rectangle / 1:1-square area selection,
 * generation controls, and result display.
 */

// ===========================================================================
// Map initialization
// ===========================================================================

const map = L.map('map', {
    center: [60.0, 18.0],  // Default: Nordic region
    zoom: 5,
    zoomControl: true,
});

// Base tile layers
const osmLayer = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    maxZoom: 19,
});

// Sentinel-2 cloudless mosaic via EOX. Native pixel resolution is ~10 m
// (≈ z14), but EOX serves overzoom tiles up to z21, so we let Leaflet
// render up to maxZoom and only stop fetching new tiles past
// maxNativeZoom — past that point tiles are upscaled rather than blank.
// Without this, switching to satellite while zoomed in (the common case
// for picking a small bbox) shows nothing. (Issue #2.)
const satelliteLayer = L.tileLayer(
    'https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2024_3857/default/GoogleMapsCompatible/{z}/{y}/{x}.jpg', {
    attribution: '&copy; <a href="https://s2maps.eu">Sentinel-2 cloudless 2024 by EOX</a>',
    maxZoom: 19,
    maxNativeZoom: 18,
});

// Transparent labels + drawn admin borders overlay (Esri Reference). This is
// the purpose-built companion to Esri's World Imagery — it ships place names
// AND actual country/state border lines in a single tile, so users can orient
// themselves over Sentinel-2 imagery. CARTO's voyager_only_labels was tried
// first but turned out to be labels-only with no drawn lines.
const labelsLayer = L.tileLayer(
    'https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}', {
    attribution: 'Boundaries &copy; <a href="https://www.esri.com/">Esri</a>',
    maxZoom: 19,
    maxNativeZoom: 16,
});

// Default to satellite — most users are picking a real-world area to map.
satelliteLayer.addTo(map);
labelsLayer.addTo(map);

// Layer control
L.control.layers({
    'Satellite (Sentinel-2)': satelliteLayer,
    'OpenStreetMap': osmLayer,
}, {
    'Labels & borders': labelsLayer,
}, { position: 'topright' }).addTo(map);

// Auto-hide labels on OSM (already has its own); auto-show on Satellite.
// Manual toggles via the overlay checkbox still work — this only fires on
// basemap switches.
map.on('baselayerchange', (e) => {
    if (e.layer === satelliteLayer && !map.hasLayer(labelsLayer)) {
        labelsLayer.addTo(map);
    } else if (e.layer === osmLayer && map.hasLayer(labelsLayer)) {
        map.removeLayer(labelsLayer);
    }
});

// ===========================================================================
// Area drawing
// ===========================================================================

const drawnItems = new L.FeatureGroup();
map.addLayer(drawnItems);

// ---------------------------------------------------------------------------
// Selection drawing tools (custom Leaflet.Draw handlers)
//
// Two shapes, both valid terrain:
//   • Square    — 1:1, the default and what most maps want.
//   • Rectangle — free aspect, for oblong regions (issue #197). Enfusion's
//                  TerrainEntity supports non-square terrain: the New Terrain
//                  dialog takes a grid size per axis. There is no ratio
//                  restriction, only the per-axis tile and maximum rules.
//
// Rectangles avoid paying for terrain the map never uses: a 20.5 x 12.5 km
// region forced to a square covers +63% more ground, and every extra square
// kilometre is elevation, imagery and OSM features fetched and processed.
//
// Rectangles were removed in v1.5.9 as part of a toolbar tidy (issue #128),
// not for a technical reason; v1.17.0 brings them back alongside the square.
// ---------------------------------------------------------------------------
const SHAPE_STYLE = {
    color: '#26cd4d',
    fillColor: '#26cd4d',
    fillOpacity: 0.15,
    weight: 2,
};

const M_PER_DEG_LAT = 111320;
function mPerDegLng(lat) {
    return 111320 * Math.cos(lat * Math.PI / 180);
}

// ---------------------------------------------------------------------------
// Terrain sizing — the drawn shape is the only size input. Grid cell size is
// locked at 2 m; the terrain grid size must be a multiple of the 128-face tile
// size on each axis, and no axis may exceed MAX_TERRAIN_GRID_SIZE.
// Mirrors config/terrain.py + config/enfusion.py.
// ---------------------------------------------------------------------------
const GRID_CELL_SIZE_M = 2;
const TERRAIN_TILE_FACES = 128;
const MAX_TERRAIN_GRID_SIZE = 16384;

// Derive one terrain axis from a drawn length in metres. Each axis snaps to a
// whole number of 128-face tiles independently and is clamped to
// MAX_TERRAIN_GRID_SIZE — so no axis can ever exceed 16384 faces x 2 m =
// 32.768 km, whatever shape the user draws. Mirrors snap_to_tile_multiple().
function deriveAxis(metres) {
    const tiles = Math.min(
        MAX_TERRAIN_GRID_SIZE / TERRAIN_TILE_FACES,
        Math.max(1, Math.round(metres / GRID_CELL_SIZE_M / TERRAIN_TILE_FACES)),
    );
    const N = tiles * TERRAIN_TILE_FACES;
    return {
        N: N,                    // terrain grid size on this axis (faces)
        tiles: tiles,            // tiles on this axis (N / 128)
        m: N * GRID_CELL_SIZE_M, // in-game length of this axis, metres
        heightmapPx: N + 1,      // heightmap pixels on this axis
    };
}

// Derive both terrain axes from a drawn bounds. `square` ties them to the
// longer axis; otherwise each axis is derived from what was actually drawn.
function deriveTerrain(bounds, square) {
    const { widthM, heightM } = boundsMetres(bounds);
    if (square) {
        const side = deriveAxis(Math.max(widthM, heightM));
        return { x: side, z: side, square: true };
    }
    return { x: deriveAxis(widthM), z: deriveAxis(heightM), square: false };
}

// Width and height of a Leaflet bounds, in metres.
function boundsMetres(bounds) {
    return {
        widthM: (bounds.getEast() - bounds.getWest())
            * mPerDegLng(bounds.getCenter().lat),
        heightM: (bounds.getNorth() - bounds.getSouth()) * M_PER_DEG_LAT,
    };
}

// Resize a layer in place so each axis equals a valid terrain size, keeping it
// centred where the user left it. What the user sees on the map is then
// exactly the terrain that will be generated — including the per-axis maximum.
function snapToTerrain(layer, square) {
    const bounds = layer.getBounds();
    const centre = bounds.getCenter();
    const t = deriveTerrain(bounds, square);
    const halfLat = (t.z.m / 2) / M_PER_DEG_LAT;
    const halfLng = (t.x.m / 2) / mPerDegLng(centre.lat);
    layer.setBounds(L.latLngBounds(
        L.latLng(centre.lat - halfLat, centre.lng - halfLng),
        L.latLng(centre.lat + halfLat, centre.lng + halfLng),
    ));
}

// Which shape a selection layer was drawn with — decides whether later edits
// and re-snaps keep it square. Defaults to square for safety.
function selectionIsSquare(layer) {
    return !layer || layer._selectionShape !== 'rectangle';
}

// Given a fixed corner and a free corner, return the bounds of the
// largest square (in metres) that fits the dragged extent. Used by both
// the draw handler (free corner = cursor) and the edit handler (free corner
// = dragged resize marker).
function squareBoundsFrom(fixed, free) {
    const dLat = free.lat - fixed.lat;
    const dLng = free.lng - fixed.lng;
    const mLat = M_PER_DEG_LAT;
    const mLng = mPerDegLng((fixed.lat + free.lat) / 2);
    const sizeM = Math.max(Math.abs(dLng) * mLng, Math.abs(dLat) * mLat);
    const newCorner = L.latLng(
        fixed.lat + (dLat >= 0 ? 1 : -1) * (sizeM / mLat),
        fixed.lng + (dLng >= 0 ? 1 : -1) * (sizeM / mLng),
    );
    return L.latLngBounds(fixed, newCorner);
}

L.Draw.Square = L.Draw.Rectangle.extend({
    statics: { TYPE: 'square' },

    options: {
        shapeOptions: { ...SHAPE_STYLE },
        metric: true,
    },

    initialize: function (map, options) {
        L.Draw.Rectangle.prototype.initialize.call(this, map, options);
        // Parent's initialize sets this.type = 'rectangle'; override it
        // AFTER the super call so CREATED events fire with layerType:'square'.
        this.type = 'square';
    },

    _drawShape: function (latlng) {
        const start = this._startLatLng;
        if (!start) return;
        const bounds = squareBoundsFrom(start, latlng);
        if (!this._shape) {
            this._shape = new L.Rectangle(bounds, this.options.shapeOptions);
            this._map.addLayer(this._shape);
        } else {
            this._shape.setBounds(bounds);
        }
    },
});

L.drawLocal.draw.toolbar.buttons.square = 'Draw a square area';

// Free-aspect rectangle. L.Draw.Rectangle already does exactly this; the
// subclass exists only to fire CREATED with layerType:'rect' so the handler
// can tell the two shapes apart. As with L.Draw.Square, `this.type` must be
// set AFTER the super call — the parent's initialize overwrites it.
L.Draw.Rect = L.Draw.Rectangle.extend({
    statics: { TYPE: 'rect' },

    options: {
        shapeOptions: { ...SHAPE_STYLE },
        metric: true,
    },

    initialize: function (map, options) {
        L.Draw.Rectangle.prototype.initialize.call(this, map, options);
        this.type = 'rect';
    },
});

L.drawLocal.draw.toolbar.buttons.rect = 'Draw a rectangular area';

// Square-aware edit handler: corner-drag preserves 1:1 aspect ratio so the
// shape stays a square while the user adjusts its size. The center marker
// (inherited from L.Edit.SimpleShape) handles moves without modification.
L.Edit.Square = L.Edit.Rectangle.extend({
    _resize: function (latlng) {
        const bounds = squareBoundsFrom(this._oppositeCorner, latlng);
        this._shape.setBounds(bounds);
        this._moveMarker.setLatLng(bounds.getCenter());
    },
});

// Custom selection toolbar (replaces L.Control.Draw entirely so the UI
// only exposes the buttons that make sense for this workflow):
//   • Square    — start drawing a new 1:1 selection
//   • Rectangle — start drawing a new free-aspect selection (issue #197)
//   • Delete    — clear the current selection (no two-step "remove mode")
// Re-uses Leaflet.Draw's CSS classes so styling matches the rest of the app.
const SelectionToolbar = L.Control.extend({
    options: { position: 'topleft' },

    onAdd: function () {
        const container = L.DomUtil.create(
            'div', 'leaflet-draw leaflet-control');

        const drawSection = L.DomUtil.create(
            'div', 'leaflet-draw-section', container);
        const drawToolbar = L.DomUtil.create(
            'div', 'leaflet-draw-toolbar leaflet-bar', drawSection);
        const squareBtn = L.DomUtil.create(
            'a', 'leaflet-draw-draw-square', drawToolbar);
        squareBtn.href = '#';
        squareBtn.title = 'Draw a square area (1:1)';
        squareBtn.setAttribute('role', 'button');

        // Sits directly below the square in the same toolbar section: square
        // stays the default, rectangle is the opt-in (issue #197).
        const rectBtn = L.DomUtil.create(
            'a', 'leaflet-draw-draw-rect', drawToolbar);
        rectBtn.href = '#';
        rectBtn.title = 'Draw a rectangular area (any aspect ratio)';
        rectBtn.setAttribute('role', 'button');

        const editSection = L.DomUtil.create(
            'div', 'leaflet-draw-section', container);
        const editToolbar = L.DomUtil.create(
            'div', 'leaflet-draw-toolbar leaflet-bar', editSection);
        const deleteBtn = L.DomUtil.create(
            'a', 'leaflet-draw-edit-remove', editToolbar);
        deleteBtn.href = '#';
        deleteBtn.title = 'Clear selection';
        deleteBtn.setAttribute('role', 'button');

        L.DomEvent.on(squareBtn, 'click', function (e) {
            L.DomEvent.stop(e);
            new L.Draw.Square(map, { shapeOptions: { ...SHAPE_STYLE } }).enable();
        });

        L.DomEvent.on(rectBtn, 'click', function (e) {
            L.DomEvent.stop(e);
            new L.Draw.Rect(map, { shapeOptions: { ...SHAPE_STYLE } }).enable();
        });

        L.DomEvent.on(deleteBtn, 'click', function (e) {
            L.DomEvent.stop(e);
            clearSelection();
        });

        L.DomEvent.disableClickPropagation(container);
        return container;
    },
});

map.addControl(new SelectionToolbar());

// ===========================================================================
// State
// ===========================================================================

let currentPolygon = null;
let currentPolygonCoords = null;
let currentJobId = null;
let currentAccessToken = null;  // Access token for downloads
let pollInterval = null;
let lastLoggedStepCount = 0;
let lastCurrentStep = '';
// Cursor: index of the next log entry we want from the server.
// Server returns logs[since:], so we advance by the number of entries received.
let logsSinceCursor = 0;

// Upper bound on rendered Activity Log lines. The server caps job.logs at
// 5000; the DOM only needs enough scrollback to be useful.
const MAX_CONSOLE_ENTRIES = 2000;

// ===========================================================================
// Event handlers
// ===========================================================================

function boundsToCoords(bounds) {
    // Closed ring as [lng, lat] pairs.
    return [
        [bounds.getWest(), bounds.getSouth()],
        [bounds.getEast(), bounds.getSouth()],
        [bounds.getEast(), bounds.getNorth()],
        [bounds.getWest(), bounds.getNorth()],
        [bounds.getWest(), bounds.getSouth()],
    ];
}

map.on(L.Draw.Event.CREATED, function (event) {
    if (event.layerType !== 'square' && event.layerType !== 'rect') return;

    // Replace any previous selection.
    drawnItems.clearLayers();

    const layer = event.layer;
    layer._selectionShape = event.layerType === 'rect' ? 'rectangle' : 'square';
    drawnItems.addLayer(layer);
    currentPolygon = layer;

    // Snap the drawn shape to a valid terrain grid size on each axis so what
    // the user sees on the map is exactly the terrain that will be generated.
    snapToTerrain(layer, selectionIsSquare(layer));

    currentPolygonCoords = boundsToCoords(layer.getBounds());
    onPolygonSelected(currentPolygonCoords);

    // Make the new square immediately editable — the user can drag the
    // center handle to move it or any corner handle to resize, without
    // pressing a separate "edit" button (issue #128).
    enableLiveEditing(layer);
});

function enableLiveEditing(layer) {
    // A square selection needs the aspect-preserving edit handler; a
    // rectangle uses Leaflet's stock one, which resizes each axis freely.
    // Always disable the existing handler before replacing — otherwise its
    // markers leak. (Leaflet auto-attaches L.Edit.Rectangle in an init hook.)
    if (layer.editing) layer.editing.disable();
    layer.editing = selectionIsSquare(layer)
        ? new L.Edit.Square(layer)
        : new L.Edit.Rectangle(layer);
    layer.editing.enable();

    // Update the sidebar bbox / size readout live while the user drags.
    // Country detection only fires after the drag ends so we don't spam
    // the detect-countries endpoint on every mousemove.
    const handler = layer.editing;
    const markers = [
        ...(handler._resizeMarkers || []),
        handler._moveMarker,
    ].filter(Boolean);

    const liveUpdate = () => {
        currentPolygonCoords = boundsToCoords(layer.getBounds());
        updateSelectionDisplay(currentPolygonCoords);
    };
    const finishEdit = () => {
        // Snap to a valid terrain size, then rebuild the edit handles so the
        // corner markers sit on the snapped bounds. The re-init is deferred so
        // the current drag event finishes unwinding before its handler is
        // torn down.
        snapToTerrain(layer, selectionIsSquare(layer));
        currentPolygonCoords = boundsToCoords(layer.getBounds());
        onPolygonSelected(currentPolygonCoords);
        setTimeout(() => enableLiveEditing(layer), 0);
    };

    markers.forEach((m) => {
        m.on('drag', liveUpdate);
        m.on('dragend', finishEdit);
    });
}

// ===========================================================================
// UI handlers
// ===========================================================================

document.getElementById('btn-generate').addEventListener('click', startGeneration);
document.getElementById('btn-stop').addEventListener('click', onStopButton);
document.getElementById('btn-clear').addEventListener('click', clearSelection);
document.getElementById('btn-close-results').addEventListener('click', closeResults);

// Console toggle handler
// Copy the whole Activity Log. The reason this exists: the log is the thing
// users paste into bug reports, and until #175 the only way to get it was
// `docker compose logs` on the host.
document.getElementById('btn-copy-console').addEventListener('click', async function() {
    const icon = this.querySelector('i');
    const text = consoleLogText();
    if (!text) return;
    try {
        await navigator.clipboard.writeText(text);
    } catch (err) {
        // Clipboard API needs a secure context; fall back to a selection so
        // the user can still copy by hand over plain HTTP.
        const range = document.createRange();
        range.selectNodeContents(document.getElementById('console-log'));
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        return;
    }
    icon.className = 'bi bi-clipboard-check';
    setTimeout(() => { icon.className = 'bi bi-clipboard'; }, 1500);
});

document.getElementById('btn-toggle-console').addEventListener('click', function() {
    const consoleLog = document.getElementById('console-log');
    const toggleBtn = this;
    const icon = toggleBtn.querySelector('i');

    if (consoleLog.classList.contains('collapsed')) {
        consoleLog.classList.remove('collapsed');
        icon.className = 'bi bi-chevron-down';
    } else {
        consoleLog.classList.add('collapsed');
        icon.className = 'bi bi-chevron-up';
    }
});

function updateSelectionDisplay(coords) {
    document.getElementById('selection-info').classList.remove('d-none');
    document.getElementById('no-selection').classList.add('d-none');

    const lngs = coords.map(c => c[0]);
    const lats = coords.map(c => c[1]);
    const west = Math.min(...lngs), east = Math.max(...lngs);
    const south = Math.min(...lats), north = Math.max(...lats);
    document.getElementById('info-bbox').textContent =
        `${south.toFixed(4)}, ${west.toFixed(4)} - ${north.toFixed(4)}, ${east.toFixed(4)}`;
    const latKm = (north - south) * 111;
    const lngKm = (east - west) * 111 * Math.cos((north + south) / 2 * Math.PI / 180);
    document.getElementById('info-size').textContent =
        `~${lngKm.toFixed(1)} x ${latKm.toFixed(1)} km`;

    // The selection auto-snaps to a valid terrain size on each axis and each
    // axis is clamped to the maximum, so any drawn selection is generatable.
    document.getElementById('btn-generate').disabled = false;
    updateLargeMapWarning();
}

function onPolygonSelected(coords) {
    // The shape changed, so the server's grid is stale until detection returns.
    authoritativeTerrain = null;
    document.getElementById('info-countries').textContent = '…';
    updateSelectionDisplay(coords);
    detectCountries(coords);
}

function onPolygonCleared() {
    authoritativeTerrain = null;
    document.getElementById('selection-info').classList.add('d-none');
    document.getElementById('no-selection').classList.remove('d-none');
    document.getElementById('info-countries').textContent = '-';
    document.getElementById('btn-generate').disabled = true;
    document.getElementById('country-sources').innerHTML = '';
    updateLargeMapWarning();
}

function clearSelection() {
    if (currentPolygon && currentPolygon.editing) {
        currentPolygon.editing.disable();
    }
    drawnItems.clearLayers();
    currentPolygon = null;
    currentPolygonCoords = null;
    onPolygonCleared();
    closeResults();
}

// Terrain grid as computed by the server, in the detected CRS's metres. The
// browser cannot work this out: it needs the projected extent of the drawn
// area, which depends on the country's CRS (issue #203). Until it arrives the
// local estimate stands in for it.
let authoritativeTerrain = null;

// Show the large-map warning under the Generate button for a selection whose
// terrain is big enough to take a long time (hours at the 32 km maximum).
function updateLargeMapWarning() {
    const el = document.getElementById('large-map-warning');
    if (!currentPolygonCoords) {
        el.classList.add('d-none');
        return;
    }

    const lngs = currentPolygonCoords.map(c => c[0]);
    const lats = currentPolygonCoords.map(c => c[1]);
    const west = Math.min(...lngs), east = Math.max(...lngs);
    const south = Math.min(...lats), north = Math.max(...lats);
    const bounds = L.latLngBounds(
        L.latLng(south, west), L.latLng(north, east));

    // Prefer the server's answer; it is the one the pipeline will use.
    const a = authoritativeTerrain;
    const t = a
        ? { x: { N: a.faces_x, m: a.size_x_m, tiles: a.tiles_x, heightmapPx: a.heightmap_px_x },
            z: { N: a.faces_z, m: a.size_z_m, tiles: a.tiles_z, heightmapPx: a.heightmap_px_z },
            square: a.faces_x === a.faces_z }
        : deriveTerrain(bounds, selectionIsSquare(currentPolygon));
    // Cost tracks total area, not the longest axis — a long thin rectangle is
    // cheaper than the square that would contain it (issue #197).
    const megaFaces = (t.x.N * t.z.N) / 1e6;
    document.getElementById('large-map-size').textContent =
        `${(t.x.m / 1000).toFixed(1)} × ${(t.z.m / 1000).toFixed(1)} km`;
    el.classList.toggle('d-none', !(megaFaces > (8192 * 8192) / 1e6));
    updateTerrainSizeDisplay(t);
}

// The terrain the pipeline will build: the values to enter in the World
// Editor "New Terrain" dialog, X and Z separately (rectangles are first-class).
function updateTerrainSizeDisplay(t) {
    document.getElementById('terrain-size-display').innerHTML =
        '<table class="table table-sm table-dark mb-0">'
        + `<tr><td>Terrain grid</td><td><strong>${t.x.N} &times; ${t.z.N}</strong>`
        + `${t.square ? '' : ' <span class="text-info">(rectangular)</span>'}</td></tr>`
        + `<tr><td>Tiles</td><td>${t.x.tiles} &times; ${t.z.tiles}</td></tr>`
        + `<tr><td>In-game size</td><td>${(t.x.m / 1000).toFixed(2)} &times; ${(t.z.m / 1000).toFixed(2)} km</td></tr>`
        + `<tr><td>Heightmap</td><td>${t.x.heightmapPx} &times; ${t.z.heightmapPx} px</td></tr>`
        + `<tr><td>Grid cell size</td><td>${GRID_CELL_SIZE_M} m</td></tr>`
        + '</table>';
}

// ===========================================================================
// Country detection
// ===========================================================================

async function detectCountries(coords) {
    try {
        const resp = await fetch('/api/detect-countries', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ polygon: coords }),
        });
        const data = await resp.json();

        // The server's terrain grid supersedes the local estimate.
        if (data.terrain) {
            authoritativeTerrain = data.terrain;
            updateLargeMapWarning();
        }

        if (data.countries && data.countries.length > 0) {
            // A territory that uses another country's sources is shown with
            // that country: "FI (Åland)" (#644).
            const territories = data.territories || {};
            document.getElementById('info-countries').textContent =
                data.countries.map(code => territories[code]
                    ? `${code} (${territories[code].name})` : code).join(', ');
            updateDataSourcesDisplay(data.countries, data.primary_country);
        }
    } catch (err) {
        console.error('Country detection failed:', err);
        document.getElementById('info-countries').textContent = 'Detection failed';
    }
}

async function updateDataSourcesDisplay(countries, primaryCountry) {
    const container = document.getElementById('country-sources');
    container.innerHTML = '';

    const countryNames = {
        'SE': 'Sweden (Lantmateriet)',
        'NO': 'Norway (Kartverket)',
        'DK': 'Denmark (Datafordeleren)',
        'FI': 'Finland (NLS/MML)',
        'EE': 'Estonia (Maa-amet)',
        'LV': 'Latvia (LGIA)',
        'LT': 'Lithuania (GIS-Centras)',
    };

    // Fetch actual data source status from backend
    let dataSourcesStatus = {};
    try {
        const resp = await fetch('/api/data-sources');
        const data = await resp.json();
        dataSourcesStatus = data.countries || {};
    } catch (err) {
        console.error('Failed to fetch data sources status:', err);
    }

    countries.forEach(code => {
        const name = countryNames[code] || code;
        const sourceInfo = dataSourcesStatus[code];

        if (!sourceInfo) {
            // Unknown country - show as unavailable
            return;
        }

        // Display based on actual status from backend
        if (sourceInfo.status === 'available' || sourceInfo.status === 'configured') {
            const icon = sourceInfo.status === 'configured'
                ? '<i class="bi bi-check-circle-fill"></i>'
                : '<i class="bi bi-check-circle"></i>';
            container.innerHTML += `<div class="mt-1">${icon} ${name} DEM (${sourceInfo.resolution_m}m)</div>`;
        } else if (sourceInfo.status === 'api_key_required') {
            container.innerHTML += `<div class="mt-1"><i class="bi bi-key"></i> ${name} DEM (API key needed)</div>`;
        } else {
            container.innerHTML += `<div class="mt-1"><i class="bi bi-x-circle"></i> ${name} DEM (${sourceInfo.note || 'unavailable'})</div>`;
        }
    });
}

// ===========================================================================
// Generation
// ===========================================================================

async function startGeneration() {
    if (!currentPolygonCoords) {
        alert('Please draw an area on the map first.');
        return;
    }

    // Read and sanitize map name
    const rawMapName = document.getElementById('map-name').value.trim();
    const mapName = rawMapName.replace(/[^A-Za-z0-9_]/g, '').substring(0, 32);

    const options = {
        features: {
            roads: document.getElementById('opt-roads').checked,
            water: document.getElementById('opt-water').checked,
            forests: document.getElementById('opt-forests').checked,
            buildings: document.getElementById('opt-buildings').checked,
            surface_masks: document.getElementById('opt-surface-masks').checked,
            road_flatten: document.getElementById('opt-road-flatten').checked,
            // #355: Rail Enfusion Redux track on main lines; off = bed only.
            rail_track: document.getElementById('opt-rail-track').checked,
            // #361: base-game power lines along the OSM lines.
            power_lines: document.getElementById('opt-power-lines').checked,
            // #369: invented LV feeders to villages; off by default (D5).
            power_feeders: document.getElementById('opt-power-feeders').checked,
            // #883: every building as its ruin; off by default.
            ruins_only: document.getElementById('opt-ruins-only').checked,
            // Forest decoration, phase 1: dead wood and understory.
            forest_decor: document.getElementById('opt-forest-decor').checked,
        },
        // #309: "auto" = the country's default object pack (SFP Objects on
        // Swedish, Norwegian and Danish maps), "none" = base game only.
        object_pack: document.getElementById('opt-object-pack').checked ? 'auto' : 'none',
        // #766: the same for Swedish Objects, asked before SFP.
        scandi_objects: document.getElementById('opt-scandi-objects').checked ? 'auto' : 'none',
    };

    // Show progress overlay
    showProgress();

    try {
        const resp = await fetch('/api/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                polygon: currentPolygonCoords,
                options: options,
                map_name: mapName || undefined,
            }),
        });
        const data = await resp.json();

        if (resp.status === 409 && data.job_id) {
            // #731: this session already has a map queued or running (the
            // page was reloaded, say). Follow that one instead.
            addConsoleLog('You already have a map in progress; showing it.', 'warning');
        }
        if (data.job_id) {
            currentJobId = data.job_id;
            currentAccessToken = data.access_token;  // Store access token for download
            setStopButton('Stop', false);
            startPolling(data.job_id);
        } else {
            hideProgress();
            alert('Failed to start generation: ' + (data.error || data.detail || 'Unknown error'));
        }
    } catch (err) {
        hideProgress();
        alert('Failed to start generation: ' + err.message);
    }
}

// ---------------------------------------------------------------------------
// Stop button (#645)
// ---------------------------------------------------------------------------
// One button, two jobs: "Stop" while the generation runs, "Close" once it has
// stopped or failed (the overlay stays open then, so the log can be read).
// The server stops at the next pipeline step, so between the click and the
// "cancelled" status the button shows "Stopping...".

let stopButtonCloses = false;

function setStopButton(label, disabled, closes = false) {
    const btn = document.getElementById('btn-stop');
    btn.disabled = disabled;
    document.getElementById('btn-stop-label').textContent = label;
    stopButtonCloses = closes;
}

function onStopButton() {
    if (stopButtonCloses) {
        hideProgress();
    } else {
        stopGeneration();
    }
}

async function stopGeneration() {
    if (!currentJobId) return;
    const jobId = currentJobId;
    setStopButton('Stopping...', true);
    try {
        const resp = await fetch(`/api/job/${jobId}/cancel`, { method: 'POST' });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        // The polling shows the rest: "Stopping..." until the job is cancelled.
    } catch (err) {
        if (jobId !== currentJobId) return;
        addConsoleLog(`Could not stop the generation: ${err.message}`, 'error');
        setStopButton('Stop', false);
    }
}

// One /status request in flight at a time (#418). The old setInterval fired
// every 500 ms whatever happened, so when the server was slow the requests
// queued up, all carrying the same log cursor, and each answer appended the
// same log lines again. Now the next poll is scheduled only once the last one
// has answered, and a slow or failed poll never ends the polling: the job
// keeps running on the server, so we keep asking.
const POLL_DELAY_MS = 500;
const POLL_SLOW_NOTICE_MS = 15000;
// A request that never settles must not end the polling: it is aborted and
// the next poll scheduled as for any failed one.
const POLL_TIMEOUT_MS = 60000;
let pollGeneration = 0;

function stopPolling() {
    pollGeneration++;
    if (pollInterval) clearTimeout(pollInterval);
    pollInterval = null;
}

function startPolling(jobId) {
    stopPolling();
    const generation = pollGeneration;
    let lastAnswerAt = Date.now();
    let slowNoticeShown = false;

    const schedule = () => {
        if (generation === pollGeneration) {
            pollInterval = setTimeout(poll, POLL_DELAY_MS);
        }
    };

    const noteNoAnswer = () => {
        const waited = Date.now() - lastAnswerAt;
        if (!slowNoticeShown && waited >= POLL_SLOW_NOTICE_MS) {
            slowNoticeShown = true;
            addConsoleLog(
                `Server has not answered for ${Math.round(waited / 1000)} s — still waiting, the job keeps running`,
                'warning',
            );
        }
    };

    const poll = async () => {
        if (generation !== pollGeneration) return;
        // Show the notice while a request is still hanging, not only after it fails.
        const slowTimer = setTimeout(noteNoAnswer, POLL_SLOW_NOTICE_MS);
        const abort = new AbortController();
        const abortTimer = setTimeout(() => abort.abort(), POLL_TIMEOUT_MS);
        let job;
        try {
            // Use public status endpoint that doesn't require auth.
            // Pass the log cursor so the server only returns new entries.
            const resp = await fetch(
                `/status/${jobId}?since=${logsSinceCursor}`,
                { signal: abort.signal },
            );
            if (resp.status === 404 || resp.status === 410) {
                clearTimeout(slowTimer);
                clearTimeout(abortTimer);
                if (generation !== pollGeneration) return;
                stopPolling();
                // 410: the server restarted under this job and says where it
                // was cut off (#687). 404: it knows nothing about the job.
                let detail = '';
                if (resp.status === 410) {
                    try { detail = (await resp.json()).detail || ''; } catch (_e) { /* plain 410 */ }
                }
                if (!detail) {
                    detail = 'The server no longer knows this job: it was most likely '
                        + 'restarted while generating, which usually means it ran out of '
                        + 'memory on a large map. Try a smaller area, or give the server '
                        + 'more memory.';
                }
                addConsoleLog(`✗ ${detail}`, 'error');
                document.getElementById('btn-generate').disabled = false;
                document.getElementById('progress-step').textContent =
                    'Job lost — the server restarted. Please generate again.';
                setStopButton('Close', false, true);
                return;
            }
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            job = await resp.json();
        } catch (err) {
            clearTimeout(slowTimer);
            clearTimeout(abortTimer);
            console.error('Polling error:', err);
            noteNoAnswer();
            schedule();
            return;
        }
        clearTimeout(slowTimer);
        clearTimeout(abortTimer);
        if (generation !== pollGeneration) return;
        if (slowNoticeShown) {
            addConsoleLog('Server is answering again', 'info');
        }
        lastAnswerAt = Date.now();
        slowNoticeShown = false;

        updateProgress(job);

        if (job.status === 'completed') {
            const problems = degradationsOf(job);
            if (problems.length) {
                addConsoleLog(
                    `⚠ Map generation finished with ${problems.length} problem(s) — see the results panel`,
                    'warning',
                );
            } else {
                addConsoleLog('✓ Map generation completed successfully!', 'success');
            }
            stopPolling();
            // Carry the log across to the results panel BEFORE hiding the
            // overlay, so it stays readable (#175).
            moveConsoleTo('results-log-slot');
            hideProgress();
            showResults(job);
        } else if (job.status === 'failed') {
            const errorMsg = job.errors.join('; ') || 'Unknown error';
            addConsoleLog(`✗ Generation failed: ${errorMsg}`, 'error');
            stopPolling();
            // A failed run is exactly when the log matters most, so leave
            // the overlay open instead of hiding it. The Generate button
            // is re-enabled so the user is not stuck.
            document.getElementById('btn-generate').disabled = false;
            document.getElementById('progress-step').textContent =
                'Generation failed — see the Activity Log below.';
            setStopButton('Close', false, true);
        } else if (job.status === 'cancelled') {
            // Stopped by the user (#645): not a failure, nothing to download.
            // The server has removed the job's files; a new generation can
            // start at once.
            stopPolling();
            document.getElementById('btn-generate').disabled = false;
            document.getElementById('progress-step').textContent =
                'Generation stopped. Nothing was saved — you can generate again.';
            const bar = document.getElementById('progress-bar');
            bar.classList.remove('progress-bar-animated');
            setStopButton('Close', false, true);
        } else {
            if (job.cancel_requested) {
                // The job stops at its next checkpoint, usually within
                // seconds (#653).
                setStopButton('Stopping...', true);
                document.getElementById('progress-step').textContent =
                    `Stopping... (${job.current_step})`;
            }
            schedule();
        }
    };

    poll();
}

// ===========================================================================
// Console logging
// ===========================================================================

function addConsoleLog(message, level = 'info') {
    const consoleLog = document.getElementById('console-log');
    const entry = document.createElement('div');
    entry.className = 'console-entry';

    const timestamp = new Date().toLocaleTimeString('en-US', { hour12: false });
    const levelLabel = level.toUpperCase().padEnd(7, ' ');

    // Build with textContent, not innerHTML: log lines carry OSM-derived text
    // (place names, file names, upstream error strings) that we don't control.
    const tsSpan = document.createElement('span');
    tsSpan.className = 'console-timestamp';
    tsSpan.textContent = `[${timestamp}]`;

    const lvlSpan = document.createElement('span');
    lvlSpan.className = `console-level ${level}`;
    lvlSpan.textContent = levelLabel;

    const msgSpan = document.createElement('span');
    msgSpan.className = 'console-message';
    msgSpan.textContent = message;

    entry.append(tsSpan, document.createTextNode(' '), lvlSpan,
                 document.createTextNode(' '), msgSpan);

    consoleLog.appendChild(entry);

    // Keep the panel bounded — a DEBUG-level run can emit thousands of lines
    // and an unbounded DOM list makes the browser crawl.
    while (consoleLog.childElementCount > MAX_CONSOLE_ENTRIES) {
        consoleLog.removeChild(consoleLog.firstElementChild);
    }

    // Auto-scroll to bottom
    consoleLog.scrollTop = consoleLog.scrollHeight;
}

function clearConsoleLog() {
    document.getElementById('console-log').innerHTML = '';
}

// The Activity Log lives inside #progress-overlay, which is hidden the moment
// a job finishes. While spline cleanup took 10-30 minutes that was invisible —
// you had ages to read the log as it scrolled. Now that generation is fast the
// overlay closes within seconds of the last line arriving, so the log has to
// outlive it (#175). Moving the DOM node keeps every entry: no copying, no
// duplicate rendering, and the toggle/copy buttons keep working because they
// move with it.
function moveConsoleTo(containerId) {
    const section = document.getElementById('console-section');
    const target = document.getElementById(containerId);
    if (section && target && section.parentElement !== target) {
        target.appendChild(section);
    }
}

function consoleLogText() {
    const consoleLog = document.getElementById('console-log');
    if (!consoleLog) return '';
    return Array.from(consoleLog.children)
        .map((entry) => entry.textContent.replace(/\s+/g, ' ').trim())
        .join('\n');
}

// ===========================================================================
// Progress display
// ===========================================================================

function showProgress() {
    document.getElementById('progress-overlay').classList.remove('d-none');
    document.getElementById('results-panel').classList.add('d-none');
    // Bring the log back from the results panel before starting a new run.
    moveConsoleTo('progress-log-anchor');
    document.getElementById('btn-generate').disabled = true;
    document.getElementById('progress-bar').style.width = '0%';
    document.getElementById('progress-bar').textContent = '0%';
    document.getElementById('progress-bar').classList.add('progress-bar-animated');
    // Stop is enabled once the server has answered with the job id (#645).
    currentJobId = null;
    setStopButton('Stop', true);
    document.getElementById('progress-step').textContent = 'Starting...';
    document.getElementById('progress-steps').innerHTML = '';
    clearConsoleLog();
    lastLoggedStepCount = 0;
    lastCurrentStep = '';
    logsSinceCursor = 0;
    addConsoleLog('Map generation job started', 'info');
}

function hideProgress() {
    document.getElementById('progress-overlay').classList.add('d-none');
    document.getElementById('btn-generate').disabled = false;
}

// #731: one map is generated at a time; the others wait in line. A map that
// has its turn can still wait for memory beside the others (#687). Both are
// one wait state to the user.
function queueText(job) {
    const w = job.wait;
    if (!w) return '';
    if (w.reason === 'queue') {
        const ahead = w.position - 1 + w.running;
        return `Waiting in queue: position ${w.position} of ${w.waiting}. ` +
            `${ahead} map${ahead === 1 ? '' : 's'} ahead of yours; ` +
            'it starts by itself — keep this page open.';
    }
    if (w.reason === 'memory') {
        return 'Waiting for memory: other maps are being generated. ' +
            'Yours starts by itself — keep this page open.';
    }
    return '';
}

function updateProgress(job) {
    const bar = document.getElementById('progress-bar');
    bar.style.width = job.progress + '%';
    bar.textContent = job.progress + '%';

    // Display new log messages from job.logs.
    // The server already sliced these to entries since `logsSinceCursor`,
    // so every entry here is new — append them all and advance the cursor.
    if (job.logs && Array.isArray(job.logs) && job.logs.length > 0) {
        for (const logEntry of job.logs) {
            addConsoleLog(logEntry.message, logEntry.level);
        }
        logsSinceCursor += job.logs.length;
    }

    document.getElementById('progress-step').textContent = queueText(job) || job.current_step;

    // Update completed steps and add new ones to console
    const stepsContainer = document.getElementById('progress-steps');
    stepsContainer.innerHTML = '';

    // Log only newly completed steps
    if (job.steps_completed.length > lastLoggedStepCount) {
        for (let i = lastLoggedStepCount; i < job.steps_completed.length; i++) {
            const step = job.steps_completed[i];
            let consoleMessage = '';

            switch (step.step) {
                case 'country_detection':
                    consoleMessage = `✓ Detected countries: ${step.countries.join(', ')} (CRS: ${step.crs})`;
                    break;
                case 'elevation_download':
                    consoleMessage = `✓ Downloaded elevation data from ${step.source} (${step.resolution_m}m resolution)`;
                    break;
                case 'osm_features':
                    const counts = step.feature_counts;
                    consoleMessage = `✓ Fetched OSM features: ${counts.roads || 0} roads, ${counts.water || 0} water, ${counts.forests || 0} forests, ${counts.buildings || 0} buildings`;
                    break;
                case 'heightmap':
                    consoleMessage = `✓ Generated heightmap: ${step.dimensions} (${step.elevation_range})`;
                    break;
                case 'surface_masks':
                    consoleMessage = `✓ Created ${step.mask_count} surface masks: ${step.surfaces.join(', ')}`;
                    break;
                case 'road_processing':
                    consoleMessage = `✓ Processed ${step.road_count} road segments`;
                    break;
                case 'feature_extraction':
                    consoleMessage = `✓ Extracted features: ${step.summary.lakes || 0} lakes, ${step.summary.rivers || 0} rivers, ${step.summary.forest_areas || 0} forests, ${step.summary.buildings || 0} buildings`;
                    break;
                case 'satellite_imagery':
                    consoleMessage = `✓ Downloaded satellite imagery from ${step.source} (${step.dimensions})`;
                    break;
                case 'coordinate_transform':
                    consoleMessage = `✓ Coordinate transformer set up (${step.method || 'auto'}, CRS: ${step.crs || 'N/A'})`;
                    break;
                case 'enfusion_project':
                    consoleMessage = `✓ Generated Enfusion project: ${step.map_name || 'unnamed'} (${step.files_created || 0} files)`;
                    break;
                case 'setup_guide':
                    consoleMessage = `✓ Generated SETUP_GUIDE.md`;
                    break;
                case 'export_organized':
                    consoleMessage = `✓ Export package organized and ZIP created`;
                    break;
            }

            if (consoleMessage) {
                addConsoleLog(consoleMessage, 'success');
            }
        }
        lastLoggedStepCount = job.steps_completed.length;
    }

    // Update visual step list
    for (const step of job.steps_completed) {
        const div = document.createElement('div');
        div.className = 'step-item completed';

        let detail = '';
        switch (step.step) {
            case 'country_detection':
                detail = `Countries: ${step.countries.join(', ')}`;
                break;
            case 'elevation_download':
                detail = `Elevation: ${step.source} (${step.resolution_m}m)`;
                break;
            case 'osm_features':
                const counts = step.feature_counts;
                detail = `Features: ${counts.roads || 0} roads, ${counts.water || 0} water, ${counts.forests || 0} forests, ${counts.buildings || 0} buildings`;
                break;
            case 'heightmap':
                detail = `Heightmap: ${step.dimensions} (${step.elevation_range})`;
                break;
            case 'surface_masks':
                detail = `Surface masks: ${step.mask_count} masks`;
                break;
            case 'road_processing':
                detail = `Roads: ${step.road_count} segments`;
                break;
            case 'feature_extraction':
                detail = `Features: ${step.summary.lakes || 0} lakes, ${step.summary.rivers || 0} rivers, ${step.summary.forest_areas || 0} forests, ${step.summary.buildings || 0} buildings`;
                break;
            case 'satellite_imagery':
                detail = `Satellite: ${step.source} (${step.dimensions})`;
                break;
            case 'coordinate_transform':
                detail = `Coordinates: ${step.method || 'auto'} (${step.crs || 'N/A'})`;
                break;
            case 'enfusion_project':
                detail = `Enfusion project: ${step.map_name || 'unnamed'} (${step.files_created || 0} files)`;
                break;
            case 'setup_guide':
                detail = `Setup guide generated`;
                break;
            case 'export_organized':
                detail = `Export organized & ZIP created`;
                break;
            default:
                // Issue #205: a step the backend emits but this switch doesn't
                // know rendered as an empty string, so the user saw a green
                // tick with no label. `satellite_imagery` did exactly that from
                // the day it was added. Fall back to the step name rather than
                // showing a blank row, so the next unhandled step is obvious
                // instead of invisible.
                detail = String(step.step || 'step')
                    .replace(/_/g, ' ')
                    .replace(/^./, c => c.toUpperCase());
                break;
        }

        div.innerHTML = `<i class="bi bi-check-circle-fill"></i> ${detail}`;
        stepsContainer.appendChild(div);
    }
}

// ===========================================================================
// Results display
// ===========================================================================

// Configured data sources that failed and fell back during this job
// (services/degraded_run.py). The job carries them; metadata.json repeats them.
function degradationsOf(job) {
    if (Array.isArray(job.degraded)) return job.degraded;
    const meta = job.result && job.result.metadata;
    return (meta && Array.isArray(meta.degraded_run)) ? meta.degraded_run : [];
}

// A degraded run must not look like a clean success: swap the green
// "Generation Complete" header and list what is missing. Built with
// textContent only, like the console log.
function renderDegradedRun(job) {
    const problems = degradationsOf(job);
    const box = document.getElementById('result-degraded');
    const title = document.getElementById('results-title');
    box.replaceChildren();

    title.replaceChildren();
    const icon = document.createElement('i');
    icon.className = problems.length ? 'bi bi-exclamation-triangle' : 'bi bi-check-circle';
    title.appendChild(icon);
    title.appendChild(document.createTextNode(
        problems.length ? ' Completed with warnings' : ' Generation Complete'
    ));
    title.classList.toggle('results-degraded', problems.length > 0);

    if (!problems.length) {
        box.classList.add('d-none');
        return;
    }

    const heading = document.createElement('div');
    heading.className = 'degraded-heading';
    heading.textContent = 'Some data was missing, fell back or was cut back — check these before using the map:';
    box.appendChild(heading);

    const list = document.createElement('ul');
    for (const p of problems) {
        const li = document.createElement('li');
        const t = document.createElement('div');
        t.className = 'degraded-title';
        t.textContent = p.title || p.key || 'Unknown problem';
        li.appendChild(t);
        if (p.detail) {
            const d = document.createElement('div');
            d.className = 'degraded-detail';
            d.textContent = p.detail;
            li.appendChild(d);
        }
        list.appendChild(li);
    }
    box.appendChild(list);
    box.classList.remove('d-none');
}

function showResults(job) {
    const panel = document.getElementById('results-panel');
    panel.classList.remove('d-none');

    renderDegradedRun(job);

    if (!job.result) return;

    const result = job.result;
    const meta = result.metadata;

    // Preview images with error handling and retry logic
    const hPreview = document.getElementById('preview-heightmap');
    const sPreview = document.getElementById('preview-surface');

    // Helper function to load preview with retry on error
    function loadPreviewWithRetry(imgElement, previewType, maxRetries = 3, retryDelay = 1000) {
        let attemptCount = 0;

        const tryLoad = () => {
            attemptCount++;
            const timestamp = Date.now();
            // Note: Preview endpoints require session cookie, not accessible via Cloudflare
            const previewUrl = `/api/job/${job.job_id}/preview/${previewType}?t=${timestamp}`;

            // Clear previous handlers
            imgElement.onerror = null;
            imgElement.onload = null;

            // Set up error handler with retry logic
            imgElement.onerror = () => {
                if (attemptCount < maxRetries) {
                    console.log(`Preview ${previewType} failed to load (attempt ${attemptCount}/${maxRetries}), retrying in ${retryDelay}ms...`);
                    setTimeout(tryLoad, retryDelay);
                } else {
                    console.error(`Preview ${previewType} failed to load after ${maxRetries} attempts`);
                    // Show fallback message
                    imgElement.alt = `${previewType.charAt(0).toUpperCase() + previewType.slice(1)} preview unavailable`;
                    imgElement.style.display = 'none';
                    const parent = imgElement.parentElement;
                    if (parent) {
                        const fallback = document.createElement('div');
                        fallback.className = 'alert alert-warning small mb-0';
                        fallback.innerHTML = `<i class="bi bi-exclamation-triangle"></i> Preview image not available`;
                        parent.appendChild(fallback);
                    }
                }
            };

            // Set up success handler
            imgElement.onload = () => {
                console.log(`Preview ${previewType} loaded successfully`);
                imgElement.style.display = 'block';
            };

            // Start loading
            imgElement.src = previewUrl;
        };

        tryLoad();
    }

    // Load both preview images with retry logic
    loadPreviewWithRetry(hPreview, 'heightmap');
    loadPreviewWithRetry(sPreview, 'surface');

    // Stats table
    const statsDiv = document.getElementById('result-stats');
    const mapNameRow = meta.map_name
        ? `<tr><td>Project Name</td><td>${meta.map_name}</td></tr>`
        : '';
    const coordRow = meta.coordinate_transform
        ? `<tr><td>Projection</td><td>${meta.coordinate_transform.method} (${meta.coordinate_transform.crs})</td></tr>`
        : '';
    statsDiv.innerHTML = `
        <table class="table table-sm table-dark mb-0">
            ${mapNameRow}
            <tr><td>Terrain Size</td><td>${meta.heightmap.terrain_size_m}</td></tr>
            <tr><td>Elevation</td><td>${meta.elevation.min_elevation_m.toFixed(1)}m - ${meta.elevation.max_elevation_m.toFixed(1)}m</td></tr>
            <tr><td>Elevation Source</td><td>${meta.elevation.source}</td></tr>
            <tr><td>Roads</td><td>${meta.roads.total_segments} segments</td></tr>
            <tr><td>Surface Masks</td><td>${meta.surface_masks.count} (${(meta.surface_masks.surfaces_present || meta.surface_masks.surfaces).join(', ')})</td></tr>
            <tr><td>Countries</td><td>${meta.input.countries.join(', ')}</td></tr>
            <tr><td>CRS</td><td>${meta.input.crs}</td></tr>
            ${coordRow}
        </table>
    `;

    // File list
    const filesDiv = document.getElementById('result-files');
    filesDiv.innerHTML = '<strong>Output:</strong>';
    if (result.files) {
        const filesGrid = document.createElement('div');
        filesGrid.className = 'files-grid';
        result.files.forEach(f => {
            const fileItem = document.createElement('div');
            fileItem.className = 'file-item';
            fileItem.innerHTML = `<span>${f}</span>`;
            filesGrid.appendChild(fileItem);
        });
        filesDiv.appendChild(filesGrid);
    }

    // Update retention warning with time remaining if available
    if (job.retention && job.retention.minutes_remaining) {
        const warningDiv = document.querySelector('.alert-warning');
        if (warningDiv) {
            warningDiv.innerHTML = `
                <i class="bi bi-clock-history"></i>
                <strong>Note:</strong> Generated files will be automatically deleted in approximately
                <strong>${job.retention.minutes_remaining} minutes</strong>.
                Please download your map package promptly.
            `;
        }
    }

    // Download button - use new download endpoint with access token
    document.getElementById('btn-download').onclick = () => {
        if (currentAccessToken) {
            window.location.href = `/download/${job.job_id}?token=${encodeURIComponent(currentAccessToken)}`;
        } else {
            // Fallback to session-based download
            window.location.href = `/download/${job.job_id}`;
        }
    };
}

function closeResults() {
    document.getElementById('results-panel').classList.add('d-none');
}

// ===========================================================================
// Initialization
// ===========================================================================

// Fetch and display data sources status
async function fetchDataSources() {
    try {
        const resp = await fetch('/api/data-sources');
        const data = await resp.json();
        // Could update the sidebar with more detailed source info
        console.log('Data sources:', data);
    } catch (err) {
        console.log('Could not fetch data sources status');
    }
}

// Fetch and display application version
async function fetchVersion() {
    try {
        const resp = await fetch('/api/health');
        const data = await resp.json();
        if (data.version) {
            document.getElementById('app-version').textContent = data.version;
        }
    } catch (err) {
        console.log('Could not fetch version info');
    }
}

// Local Overpass sidecar indicator.
//
// The sidecar is optional and its import runs for a long time on first boot,
// so the UI has to distinguish "still building" from "broken" — and flag the
// one case that needs the operator to act: a config change that has not been
// applied to the running container yet.
const LOCAL_OSM_STATES = {
    ready:            { cls: 'alert-success', icon: 'bi-hdd-network',      label: 'Local OSM' },
    importing:        { cls: 'alert-info',    icon: 'bi-arrow-repeat',     label: 'Local OSM importing' },
    stale:            { cls: 'alert-warning', icon: 'bi-clock-history',    label: 'Local OSM stale' },
    restart_required: { cls: 'alert-warning', icon: 'bi-exclamation-triangle', label: 'Restart required' },
    misconfigured:    { cls: 'alert-danger',  icon: 'bi-x-octagon',        label: 'Local OSM misconfigured' },
    unknown:          { cls: 'alert-secondary', icon: 'bi-question-circle', label: 'Local OSM' },
};

function renderLocalOsmStatus(data) {
    const el = document.getElementById('local-osm-status');
    if (!el) return;

    // No sidecar configured is the normal setup — show nothing at all.
    if (!data || !data.enabled || data.state === 'disabled') {
        el.classList.add('d-none');
        return;
    }

    const style = LOCAL_OSM_STATES[data.state] || LOCAL_OSM_STATES.unknown;
    el.className = `alert small py-2 px-3 mb-3 ${style.cls}`;

    const bits = [];
    // `label` names a merged sidecar by its countries; `region` is the raw path.
    if (data.label || data.region) bits.push(escapeHtml(data.label || data.region));
    if (typeof data.data_age_hours === 'number') {
        bits.push(data.data_age_hours < 24
            ? `${Math.round(data.data_age_hours)}h old`
            : `${(data.data_age_hours / 24).toFixed(1)}d old`);
    }
    const detail = bits.length ? ` <span class="opacity-75">(${bits.join(', ')})</span>` : '';

    el.innerHTML =
        `<i class="bi ${style.icon}"></i> <strong>${style.label}</strong>${detail}` +
        (data.message ? `<div class="mt-1 opacity-75">${escapeHtml(data.message)}</div>` : '');
    el.classList.remove('d-none');
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

async function fetchLocalOsmStatus() {
    try {
        const resp = await fetch('/api/osm/local-status');
        renderLocalOsmStatus(await resp.json());
    } catch (err) {
        console.log('Could not fetch local Overpass status');
    }
}

fetchDataSources();
fetchVersion();
fetchLocalOsmStatus();
// Re-check periodically: an initial import finishes on its own, and a config
// change made in .env should surface without the user reloading the page.
setInterval(fetchLocalOsmStatus, 60000);
