# Troubleshooting Guide

## Session Issues Behind Reverse Proxy

### Symptoms
- Progress bar shows "undefined" during map generation
- 404 errors when polling job status
- New session created on every request (visible in logs)
- Logs show `cookie_present=True` but sessions still being recreated

### Root Cause
The reverse proxy (nginx/Cloudflare) is not properly forwarding the `Cookie` header to the FastAPI application, causing sessions to be lost between requests.

### Diagnosis

1. **Check application logs** for warnings like:
   ```
   WARNING: New session created despite cookie present for /api/job/...
   WARNING: No cookies received at all for /api/job/...
   ```

2. **Check if cookies are set in browser**:
   - Open Developer Tools (F12)
   - Go to Application/Storage → Cookies
   - Look for `arma_session` cookie
   - If missing, the application isn't setting cookies properly
   - If present, the reverse proxy isn't forwarding it

3. **Test cookie forwarding**:
   ```bash
   # Test with curl to see if cookies work
   curl -c cookies.txt -b cookies.txt http://your-domain.com/api/health
   curl -b cookies.txt http://your-domain.com/api/health
   # Both should return the same session in the response
   ```

### Solution

#### For Nginx Users

Update your nginx configuration to explicitly forward Cookie headers:

```nginx
location / {
    proxy_pass http://arma_app;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header Cookie $http_cookie;  # <-- THIS IS CRITICAL
    proxy_set_header Connection "";
}
```

**Important**: Add `proxy_set_header Cookie $http_cookie;` to **ALL** location blocks that proxy to the application.

See `config/nginx/arma-map-generator.conf.example` for the complete configuration.

#### For Cloudflare Tunnel Users

If using Cloudflare Tunnel (cloudflared), ensure:

1. **Tunnel configuration** (`~/.cloudflared/config.yml`):
   ```yaml
   tunnel: <your-tunnel-id>
   credentials-file: /path/to/credentials.json

   ingress:
     - hostname: your-domain.com
       service: http://localhost:443
       originRequest:
         noTLSVerify: false
         # Cloudflare Tunnel should preserve cookies by default
     - service: http_status:404
   ```

2. **Nginx configuration** must forward cookies (see above)

3. **Cloudflare dashboard settings**:
   - Disable "Browser Integrity Check" if it's interfering
   - Check "Security" → "Settings" for any rules blocking cookies
   - Ensure "Cookie" is not in the list of stripped headers

#### For Apache Users

If using Apache as reverse proxy:

```apache
<VirtualHost *:443>
    ServerName your-domain.com

    ProxyPreserveHost On
    ProxyPass / http://127.0.0.1:8080/
    ProxyPassReverse / http://127.0.0.1:8080/

    # These directives preserve cookies
    ProxyPassReverseCookiePath / /
    ProxyPassReverseCookieDomain 127.0.0.1 your-domain.com
</VirtualHost>
```

### Verification

After applying the fix:

1. **Restart your reverse proxy**:
   ```bash
   # Nginx
   sudo nginx -t && sudo systemctl reload nginx

   # Apache
   sudo apachectl configtest && sudo systemctl reload apache2

   # Cloudflare Tunnel
   sudo systemctl restart cloudflared
   ```

2. **Clear browser cookies** for your domain

3. **Test the application**:
   - Draw a polygon on the map
   - Click Generate
   - Progress bar should update correctly
   - Check logs for "Existing session" messages (not "New session created")

4. **Check application logs**:
   ```bash
   docker compose logs -f web
   ```

   You should see:
   ```
   INFO: Cookie 'arma_session' found with value: ABC12345...
   DEBUG: Existing session ABC12345... retrieved for /api/job/...
   ```

---

## Other Common Issues

### Issue: "Access denied" errors on job status

**Symptoms**: 403 errors when trying to access job status or download results.

**Cause**: Session mismatch - the job was created by a different session than the one requesting access.

**Solution**:
- Ensure cookies are working (see above)
- Don't share job URLs between different browsers/devices
- Check if browser is blocking third-party cookies

### Issue: Docker container crashes on startup

**Symptoms**: Container exits immediately with GDAL errors.

**Cause**: Missing GDAL dependencies or incorrect Python environment.

**Solution**:
```bash
# Full nuclear restart — removes volumes, rebuilds from scratch, starts fresh, and tails logs
docker compose down -v && docker compose build --no-cache && docker compose up -d && docker compose logs -f
```

### Issue: Elevation data download fails

**Symptoms**: Jobs fail during "Downloading elevation data" step.

**Cause**:
- Missing API keys for country-specific services
- OpenTopography API rate limit
- Network connectivity issues
- Country API returning HTTP 500 due to oversized area request (see below)

**Solution**:
1. Check `.env` file has required API keys
2. Check OpenTopography API key is valid
3. Test connectivity:
   ```bash
   curl "https://portal.opentopography.org/API/globaldem?demtype=COP30&south=58.8&north=58.9&west=16.5&east=16.6&outputFormat=GTiff&API_Key=YOUR_KEY"
   ```

### Issue: Finland (NLS) elevation returns HTTP 500

**Symptoms**: Logs show `HTTP error fetching elevation from Finland: 500` with error `"exceptionCause" is null`.

**Cause**: The Maanmittauslaitos WCS has a **maximum request area of 10 000 × 10 000 metres** for elevation data (and max 5 000 px per axis). Requests for larger areas cause a server-side crash.

**Solution**: The application now automatically chunks oversized requests into tiles that fit within the API limits and merges the results. If you still see this error, ensure you are running the latest version:
```bash
docker compose down -v && docker compose build --no-cache && docker compose up -d && docker compose logs -f
```

### Issue: Denmark elevation falls back to 30 m (403 Forbidden from Dataforsyningen)

**Symptoms**: Logs show `HTTP error fetching elevation from Denmark: 403` for `api.dataforsyningen.dk/dhm_wcs_DAF`, then a fallback to Copernicus 30 m.

**Cause**: Dataforsyningen closed `dhm_wcs_DAF` in its 2026-11-30 platform move. The DHM terrain model now comes from Datafordeleren, which takes an API key instead of the old token.

**Solution**: Create a free API key at [portal.datafordeler.dk](https://portal.datafordeler.dk/) (create a user, add an IT-system, then IT-system → API-Keys → Opret) and set `DATAFORDELER_API_KEY` in `.env`. `DATAFORSYNINGEN_TOKEN` is no longer read. A new key can return `401 Unrecognized Authentication key` for about 15 minutes after it is created.

### Issue: Denmark elevation returns "Unsupported FORMAT value"

**Symptoms**: Logs show `WCS 1.0.0 returned XML error: Unsupported FORMAT value`.

**Cause**: The DHM WCS only supports `FORMAT=GTiff` — not `image/tiff`. Earlier versions of the application used the wrong format string.

**Solution**: This is now fixed. Rebuild to pick up the corrected format:
```bash
docker compose down -v && docker compose build --no-cache && docker compose up -d && docker compose logs -f
```

### Issue: Sweden (Lantmäteriet) elevation returns errors or falls back to 30m

**Symptoms**: Logs show `Cannot fetch STAC elevation: no authentication credentials` or `OAuth2 auth for Sweden not yet implemented` and Sweden always uses OpenTopography 30m fallback.

**Cause**:
- Missing or incorrect Lantmäteriet credentials
- Using old environment variable names (`LANTMATERIET_CLIENT_ID` / `LANTMATERIET_CLIENT_SECRET`)

**Solution**:
1. Register at [apimanager.lantmateriet.se](https://apimanager.lantmateriet.se/) for free credentials
2. Update your `.env` file with the **new** variable names:
   ```bash
   # OLD (no longer used):
   # LANTMATERIET_CLIENT_ID=
   # LANTMATERIET_CLIENT_SECRET=

   # NEW:
   LANTMATERIET_USERNAME=your_username
   LANTMATERIET_PASSWORD=your_password
   ```
3. Rebuild the container:
   ```bash
   docker compose down && docker compose up --build -d
   ```

**Note**: Without credentials, Sweden gracefully falls back to OpenTopography (30m), Sentinel-2 (10m imagery), and OSM (vector features). All fallbacks work without any credentials.

### Issue: Lantmäteriet STAC elevation returns 403 on asset downloads

**Symptoms**: Logs show `STAC Höjd: searching for elevation items` (search succeeds with items found) but then `HTTP 403 Forbidden` and `not entitled to this product`. Before v1.20.5 the message read `account is NOT authorized for Höjddata downloads`.

**Cause**: The STAC catalog search at `api.lantmateriet.se/stac-hojd/v1` is open, but the downloads at `dl1.lantmateriet.se` need Basic Auth **and** a permission for that specific product. No credentials gives 401. Valid credentials without the product give 403.

The catalog holds three collections, and each is its own permission:

| Collection | Catalog title (Geotorget permission) | Used by this app |
|---|---|---|
| `dtm-cog` | Markhöjdmodell (Markhöjdmodell Nedladdning) | **Yes**, bare-earth terrain |
| `dsm-cog` | Ythöjdmodell | No, it includes tree canopy and rooftops |
| `dsm-skoglig-copc` | Laserdata Skog | No, it is point clouds |

Versions before v1.20.5 searched without a collection filter. Lantmäteriet's catalog returns `dsm-cog` first, so an account with only Markhöjdmodell got a 403 on the first surface-model tile, and the whole fetch aborted. **Update to v1.20.5 or later** before changing anything on your account.

**Solution** (v1.20.5+, still 403):
1. Log in at [geotorget.lantmateriet.se](https://geotorget.lantmateriet.se/) and open your API user's **Behörigheter** (permissions).
2. Check that **Markhöjdmodell Nedladdning** (`https://api.lantmateriet.se/stac-hojd/v1`) is listed. If it isn't, apply for it. It's free, but it is granted separately.
3. Test manually. This fetches only the first 1 KB of a 260 MB tile:
   ```bash
   # 206 = authorized, 403 = credentials OK but no Markhöjdmodell permission, 401 = bad credentials
   curl -o /dev/null -w "%{http_code}
" -r 0-1023 -u "your_username:your_password"      "https://dl1.lantmateriet.se/hojd/data/grid/mhm/67_5/m672_53.tif"
   ```

**Note**: Without Markhöjdmodell access, elevation falls back to Copernicus COP30 (30 m). The orthophoto services use separate permissions and may work when elevation doesn't.

### Issue: Lantmäteriet orthophoto/STAC returns empty data

**Symptoms**: Logs show `No elevation data found in STAC Höjd search` or `Lantmäteriet orthophoto unavailable, falling back to Sentinel-2`.

**Cause**: The STAC API may not have coverage for the requested area, or the API may be temporarily unavailable.

**Solution**: This is expected behavior — the application automatically falls back to Sentinel-2 imagery and OpenTopography elevation. Check the Lantmäteriet API status at [apimanager.lantmateriet.se](https://apimanager.lantmateriet.se/).

### Issue: Lantmäteriet orthophoto imagery looks outdated

**Symptoms**: Satellite imagery for Swedish maps shows old buildings/roads or outdated development.

**Cause**: Lantmäteriet Historical Orthophotos use the 2005 color layer (`OI.Histortho_color_2005`), the most recent color imagery available through this WMS service.

**Solution**: If you need more current imagery, you can disable Lantmäteriet credentials temporarily (remove from `.env`) and the application will use Sentinel-2 Cloudless 2021 imagery instead (lower resolution but more current).

### Issue: Swedish block fields (Blockig mark) not used

The Activity Log of a Swedish map says what became of Lantmäteriet's
`mark_sverige.zip` (setup: [docs/setup.md](docs/setup.md#optional-swedish-block-fields-of-stones-lantmäteriet-blockig-mark)).
The map is always built; only the dense block fields of stones are missing.

| The log says | Cause | Fix |
|---|---|---|
| *not used, no file in the user geodata folder* | The folder is empty, or not mounted (`USER_GEODATA_DIR` unset). | Put the file in the folder. With an older `docker-compose.yml` there is no mount: take the current one (see the upgrade table in setup.md), then `docker compose up -d`. |
| *looked for …/mark_sverige.gpkg or mark_sverige.zip and found neither* | The folder has other files, or the file was renamed. | Keep Lantmäteriet's names: `mark_sverige.zip` or `mark_sverige.gpkg`. |
| *… is not Topografi 50's mark file* | Another theme (e.g. `vagar_sverige.zip`) renamed, another product, or a zip without a GeoPackage. | Download the theme *Mark* of Topografi 50 Nedladdning, vektor, GeoPackage, Sverige. |
| *… could not be read* (the map is also flagged as degraded) | A truncated download, a file the app may not read, or too little space to unpack the zip (about 6 GB needed once). | Check `ls -l` (size about 2.5 GB, readable by others: `chmod a+r`), free space in the output volume, and `docker compose logs arma-map-generator` for the error. Download it again if it is damaged. |

Check from the host that the container sees the file:

```bash
docker compose exec arma-map-generator ls -l /app/user_geodata
```

### Issue: Overpass API returning 504 timeout errors

**Symptoms**: Logs show timeouts or errors cycling through multiple endpoints, or map features (roads, water, forests, buildings) are missing from the output.

**Cause**: The Overpass API (used for OpenStreetMap data) is a public service that can be overloaded. Public instances also publish a per-IP concurrency budget — `overpass-api.de` advertises 2 slots — and answer anything over it with a 504.

**Solution**: Before each generation the app probes every mirror in parallel, drops the ones that fail, and queries the fastest survivor first. All feature categories travel in a single merged query, so a generation needs one query slot rather than five, and successful responses are cached on disk for `OVERPASS_CACHE_TTL_HOURS` (default 24) so a repeat of the same area never hits the network. If all mirrors fail:
1. Try again later — the public instances may be temporarily overloaded
2. Try a smaller polygon area — large areas generate heavier Overpass queries
3. Check Overpass status: [overpass-api.de/api/status](https://overpass-api.de/api/status)

**Note**: The planet mirrors all serve identical OpenStreetMap data — the differences are only in server capacity and uptime. Regional mirrors (e.g. `overpass.osm.ch`, which holds Switzerland only) are the exception: they are offered solely for the country they cover, because outside it they answer every query with zero elements rather than an error.

To exclude the VK Maps mirror (Russian-operated), set `OVERPASS_DISABLE_VK=1`. To disable response caching, set `OVERPASS_CACHE_ENABLED=0`.

### Removing the dependency entirely: the local Overpass sidecar

If public mirrors keep letting you down, run your own. Set `OVERPASS_LOCAL_COUNTRIES` to one or more ISO country codes in `.env` (e.g. `SE` or `SE,NO,DK`), then:

```bash
docker compose --profile local-osm up -d
```

The sidecar downloads that country's Geofabrik extract, builds an Overpass database, and then keeps itself current from the mirror's diff stream. No cron job is involved. It sweeps for diffs once a week by default — OSM geometry does not move fast enough for a terrain generator to notice, and the mirrors are volunteer-run. Lower `OVERPASS_UPDATE_SLEEP` if you want fresher data; anything under an hour is clamped.

**What to expect on first boot.** The import takes hours for a large country and needs roughly 10x the compressed extract on disk — Sweden's 0.76 GB extract lands near 8 GB. Nothing breaks meanwhile: the app keeps using public mirrors, and the web UI shows a progress banner until the sidecar answers.

**Changing country.** Edit `OVERPASS_LOCAL_COUNTRIES` and restart the sidecar:

```bash
docker compose --profile local-osm up -d --force-recreate overpass-local
```

The init step notices the change, clears the old database and re-imports. Until you restart, the web UI flags that the running container no longer matches `.env`.

**Coverage.** The sidecar holds the listed countries, not the planet. The app only queries it for areas inside those countries and uses the public pool everywhere else — you don't choose per generation, and there is no way to accidentally ask a Sweden extract about France. Which source served a generation is recorded in the Activity Log and in the SETUP_GUIDE's Data Sources appendix.

### Sidecar cannot download the extract — connections to download.geofabrik.de time out

```
Failed to download planet file. HTTP status code: 000
```

or, from v1.11.0 on, the clearer form:

```
FATAL: the downloaded extract is empty.
  The download did not fail loudly -- curl reports 000 for both a
  file:// read and a connection that never opened...
```

**Cause**: almost never a changed URL. `https://download.geofabrik.de/<region>-latest.osm.pbf` and `<region>-updates/` are still correct. Geofabrik **firewalls IP addresses that re-download large extracts repeatedly**, and the block is a silent packet drop, so connections hang and time out instead of returning 403 or 404. Confirm it from the host — a block hits your browser too, not just Docker:

```bash
curl -sSI --max-time 15 https://download.geofabrik.de/europe/sweden-latest.osm.pbf
```

A `Failed to connect ... Could not connect to server` after the full timeout, while other sites load normally, is a firewall block. A `404` would mean a genuinely wrong path.

Repeated failed imports are the usual cause: before v1.11.0 a failed import left no database, so every container restart pulled the whole extract again.

**Fix — switch mirrors.** In `.env`:

```bash
OVERPASS_LOCAL_MIRROR=osmfr
```

Then recreate the sidecar:

```bash
docker compose --profile local-osm up -d --force-recreate overpass-local
```

[download.openstreetmap.fr](https://download.openstreetmap.fr/) serves the same data with minutely diffs. It covers SE NO DK FI DE PL RU GB FR ES IT AT CH CZ NL BE UA SK PT IE, but **not** EE, LV, LT, RO, HU, HR, RS, BG, GR or IS — asking for one of those is reported as a config error at startup rather than failing mid-import. Switching mirrors does not re-import: the region marker is mirror-independent.

**Fix — use an extract you already have.** If you downloaded the PBF before the block (or from another machine), drop it on the volume and point the sidecar at it:

```bash
docker run --rm -v arma-map-generator_overpass_db:/db -v "$PWD:/src" alpine sh -c "mkdir -p /db/extract_cache && cp /src/sweden-latest.osm.pbf /db/extract_cache/planet-europe_sweden.osm.pbf"
```

The launcher prefers that file over any download, with no configuration needed — the name must match `planet-<region with / replaced by _>.osm.pbf`. For a path of your own, set `OVERPASS_PLANET_URL=file:///db/whatever.osm.pbf` instead; it overrides the mirror entirely. Pair it with `OVERPASS_DIFF_URL` if you want updates.

**Getting unblocked.** Geofabrik's contact address is on their [legal notice](https://www.geofabrik.de/geofabrik/imprint.html). They are reasonable about it — explain what caused the repeated downloads and that it is fixed.

**Not repeating it.** From v1.12.0 the Overpass container is never given a download URL at all. The init step fetches the extract once, onto its own volume, and hands the sidecar a local file — so no restart of the sidecar, and no `docker compose up`, can cost bandwidth. If the fetch itself fails it is capped: three failed attempts in six hours, or three times the extract size in twenty-four, and it refuses and exits non-zero, which via `depends_on: service_completed_successfully` means the sidecar never starts.

**This needs a `docker-compose.yml` change.** Add the `overpass_extract` volume:

```yaml
volumes:
  overpass_extract:
```

and mount it — `overpass_extract:/extract` on `overpass-local-init`, `overpass_extract:/extract:ro` on `overpass-local`. Without it the app falls back to keeping the extract inside the database volume and logs a warning; that still works, but wiping the database then costs another full download.

**Retrying an import without re-downloading.** This is now the correct recovery — it keeps the extract:

```bash
docker compose --profile local-osm down
```

```bash
docker volume rm arma-map-generator_overpass_db
```

```bash
docker compose --profile local-osm up -d
```

Only remove `arma-map-generator_overpass_extract` if you actually want to re-download, or to clear the attempt ledger after fixing whatever was failing.

### Sidecar imports fine, then every query fails with "Permission denied"

```
runtime error: open64: 13 Permission denied /db/db//osm3s_osm_base Unix_Socket::7
```

and `/api/osm/local-status` reports `importing` forever with a `JSONDecodeError`, because Overpass returns that error as HTML even when asked for JSON.

**Cause**: errno 13, not errno 2 — the database is complete and the file exists; the process cannot reach it. `wiktorn/overpass-api` creates `/db` as the `overpass` user's home directory, and Debian bookworm's `adduser` defaults home directories to `0700`. Its Dockerfile fixes ownership on the next line but never the mode. Meanwhile supervisord runs `fcgiwrap` as user `nginx`, which then cannot traverse into `/db` to reach the dispatcher socket. A named volume copies the mode when first populated, so it survives every restart.

**Fix**: upgrade to v1.14.0 — the init step corrects the mode on every start. To unstick a running container immediately:

```bash
docker compose exec -u root overpass-local chmod 0755 /db
```

No restart needed; the next query succeeds.

### Sidecar serves fine but its data never updates

`docker compose logs overpass-local` repeats:

```
FileNotFoundError: [Errno 2] No such file or directory: '/db/replicate_id'
rm: cannot remove '/db/diffs/changes.osc': No such file or directory
```

**Cause**: `/db/replicate_id` holds the sidecar's position in the mirror's diff stream. The upstream image writes it once, during the import, and the update loop cannot create it — so if that one write is lost, the sidecar serves perfectly and silently ages forever.

It is easy to lose. The seeding script ends in `) 2>&1 | tee -a /db/changes.log` with no `pipefail`, so the pipeline reports `tee`'s exit status — always zero. A momentary DNS or network fault during that single call is invisible: the entrypoint sees success, writes `/db/init_done`, and the sidecar is permanently stuck.

If instead it downloads diffs and then dies on `PermissionError: [Errno 13] ... '/db/replicate_id'`, the sequence file exists but is owned by `root` while the update loop runs as `overpass`. pyosmium rewrites that file after every batch, so the loop re-downloads the same diffs on every cycle. Fixed in v1.14.1; to unstick a running container:

```bash
docker compose exec -u root overpass-local chown --reference=/db /db/replicate_id
```

**Fix**: upgrade to v1.14.1, which seeds the file from our init container — reading the replication timestamp from the PBF before it is converted, resolving the matching sequence on the configured mirror, and reporting loudly if it cannot. An install already in this state self-heals on the next start.

### Sidecar fails with "bunzip2: (stdin) is not a bzip2 file"

```
bzip2 error: read failed: -5
bunzip2: (stdin) is not a bzip2 file.
Reading XML file ...Parse error at line 1: no element found
Failed to process planet file
```

**Cause**: the Overpass importer runs `bunzip2 < planet.osm.bz2 | update_database` and requires genuine bzip2-compressed OSM XML. Geofabrik publishes only `.osm.pbf`, so the file must be converted after download. This affected v1.10.0, which passed the PBF through unconverted.

From v1.13.0 the conversion happens in the init container with a parallel compressor, and the result is kept, so this step is minutes rather than an hour and a retry does not repeat it. If the init logs say `no parallel bzip2 in this image`, the conversion falls back into the sidecar single-threaded — that still works, it is just slow.

**Fix**: upgrade to v1.10.1 or later. The conversion ships **inside the app image**, so `docker compose pull` is enough — there is nothing to add to `docker-compose.yml` for this particular fix. Clear the half-built database volume and start again (on v1.12.0+ this keeps the downloaded extract, so it costs no bandwidth):

```bash
docker compose --profile local-osm down
```

```bash
docker volume rm arma-map-generator_overpass_db
```

```bash
docker compose --profile local-osm up -d
```

**If you hit this on v1.10.0**, also note the service used `restart: unless-stopped`, so the failing container re-downloaded the whole extract on every retry — one deployment sent 300+ GB to Geofabrik this way and was firewalled. v1.10.1 caps it at `restart: on-failure:3`; v1.12.0 removes the download from that container entirely. Stop the stack before doing anything else if you see that loop on an older version.

**Useful checks:**

```bash
docker compose logs -f overpass-local
```

```bash
curl -s localhost:8080/api/osm/local-status
```

### Issue: Jobs take very long time

**Symptoms**: Generation taking 5+ minutes for small areas.

**Cause**:
- Large polygon area
- High-resolution elevation data
- Slow external API responses
- Container resource constraints

**Solution**:
1. Reduce polygon size
2. Check Docker resource limits in `docker-compose.yml`
3. Monitor container resources:
   ```bash
   docker stats arma-map-generator-1
   ```

---

## Getting Help

If you're still experiencing issues:

1. **Collect diagnostic information**:
   ```bash
   # Application logs (last 100 lines)
   docker compose logs --tail=100 web > app-logs.txt

   # Nginx error logs
   sudo tail -n 100 /var/log/nginx/arma-map-generator.error.log > nginx-error.txt

   # System info
   docker compose ps > docker-status.txt
   docker stats --no-stream >> docker-status.txt
   ```

2. **Enable debug logging**:
   - Edit `webapp/main.py`
   - Change `level=logging.INFO` to `level=logging.DEBUG`
   - Restart container: `docker compose restart web`

3. **Create an issue** on GitHub with:
   - Description of the problem
   - Steps to reproduce
   - Log files (remove any sensitive information)
   - Your reverse proxy configuration (remove domain names/IPs)
   - Browser and OS information

---

## Useful Commands

```bash
# Nuclear restart — tears down everything, rebuilds from scratch, and tails the logs
docker compose down -v && docker compose build --no-cache && docker compose up -d && docker compose logs -f

# View real-time logs
docker compose logs -f web

# Restart application without rebuilding
docker compose restart web

# Rebuild and restart
docker compose up --build -d

# Check nginx configuration
sudo nginx -t

# View nginx access logs
sudo tail -f /var/log/nginx/arma-map-generator.access.log

# Check active sessions in application
curl http://localhost:8080/api/health | jq '.sessions'

# Test session persistence
curl -c /tmp/cookies.txt http://localhost:8080/api/health
curl -b /tmp/cookies.txt http://localhost:8080/api/health
# Should show same session ID in both responses
```
