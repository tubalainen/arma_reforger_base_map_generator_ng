# Bundled geodata

## `ne_10m_admin_0_countries.geojson`

- **Dataset:** Natural Earth — Admin 0 Countries, 1:10m scale
- **Source:** https://www.naturalearthdata.com/downloads/10m-cultural-vectors/
- **Mirror used for download:** https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson
- **Licence:** Public domain (no attribution required, but appreciated). See https://www.naturalearthdata.com/about/terms-of-use/
- **Used by:** `webapp/services/country_detector.py` — built into a Shapely `STRtree` at import time for offline country detection.

To refresh the file, re-download from the mirror URL above and overwrite this file.
Country features are matched on the `ISO_A2_EH` property (the "Egypt/Hala'ib"-corrected ISO A2 code).

## `topografi50_power_lines.json.gz`

- **Dataset:** Lantmäteriet — Topografi 50 Nedladdning, vektor, theme Ledningar, layer `ledningslinje`
- **Version:** 2026.05. The file `ledningar_sverige.gpkg` is dated 2026-10-16 and was downloaded 2026-12-09. The extract's `uttag.json` lists `ledningslinje` 13,220 rows (it matches the GeoPackage), `transformatoromrade` 563 and `transformatoromradespunkt` 2,581, whole Sweden, EPSG:3006. All of this is also inside the file (`provenance`).
- **Source:** https://geotorget.lantmateriet.se/geodataprodukter/topografi-50-nedladdning-vektor (a free Geotorget order, Sverige, GeoPackage, downloaded by hand from the web)
- **Licence:** CC0 1.0
- **Kept:** objekttypnr 1702 Kraftledning stam, 1703 Kraftledning region, 1704 Kraftledning fördelning (mountain area only); everything else, and every other attribute, is dropped. Coordinates are whole metres in EPSG:3006.
- **Used by:** `webapp/services/lantmateriet/topografi_power.py` — Swedish power lines where OpenStreetMap has none (#370).

To refresh it, download `ledningar_sverige.gpkg` again from Geotorget and run
`python webapp/scripts/build_topografi50_power.py ledningar_sverige.gpkg --version <product version> --downloaded <YYYY-MM-DD> --file-date <the gpkg's date> --uttag uttag.json`.
`--uttag` checks the row count and copies only the file name and table counts. The order's identity is never read into the output.
The script is deterministic: the same input gives the same bytes.
