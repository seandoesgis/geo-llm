# geo-llm

Draw a polygon on a map, ask a question, get a plain-English answer grounded in real spatial data — land use, places, buildings, roads, demographics, transit, and jobs — for any configurable geographic region.

Built on fully open data: Overture Maps, Census ACS, LEHD LODES, and GTFS feeds auto-discovered from the Mobility Database.

## Why This Approach

LLMs are good at synthesis and explanation but bad at spatial recall — they may hallucinate facts about a specific neighborhood, and their training data is always at least months stale. The solution is to keep the LLM out of the retrieval step entirely.

Instead of asking the model what it knows about an area, we tell it. Each H3 cell is pre-aggregated into a single compact line covering land use, places, buildings, roads, demographics, transit supply, and job counts. A drawn polygon maps deterministically to a small set of cells, those cells are fetched by key lookup (no similarity search, no embeddings), and the resulting structured context is handed to the model with a clear question. The model's only job is synthesis — reading across 5–40 data-dense lines and producing a plain-English answer.

This keeps context tight and token-efficient (a 40-cell block is roughly 1,500 tokens), answers grounded in current data rather than training memory, and latency predictable. Changing the region or adding a new data layer doesn't require retraining or re-embedding anything — just re-run the relevant pipeline script.

## How It Works

1. User draws a polygon on a web map
2. The API finds all H3 cells intersecting that polygon at an auto-selected resolution
3. Each cell's pre-aggregated data is fetched from DuckDB
4. Claude synthesizes the data into a plain-prose answer on the fly

No pre-generated summaries are stored. Every response is generated fresh from structured cell data.

## Stack

| Layer | Technology |
|---|---|
| Map UI | MapLibre GL JS + Carto dark tiles |
| API | FastAPI + uvicorn |
| Spatial index | H3 hexagonal grid (r5 / r7 / r9) |
| Data store | DuckDB (`data/cell_store.duckdb`) |
| LLM | Claude Haiku (`claude-haiku-4-5-20251001`) |

## Data Sources

All core data is open and nationally available. The default bounding box covers the Philadelphia metro area. To use a different region, set `BBOX` in `.env` — state and county FIPS codes are auto-discovered from the bbox via the Census TIGERweb API.

| Dataset | Source | Script |
|---|---|---|
| Places, buildings, roads, land use | Overture Maps (latest release auto-detected via STAC) | `ingest.py` |
| Census block geometries | Census TIGER/Line 2020 `tabblock20` shapefiles | `lodes.py` |
| Census block group geometries | Census TIGER/Line 2020 `BG` shapefiles | `acs.py` |
| Demographics (population, income, housing, commute) | ACS 2023 5-year estimates — Census API | `acs.py` |
| Jobs by sector | LEHD LODES 2021 Workplace Area Characteristics | `lodes.py` |
| Transit stops and schedules | GTFS feeds — auto-discovered from Mobility Database by bbox | `gtfs.py` |

### Bringing your own data

The enrichment scripts follow a common pattern: join an external dataset to `cell_summaries` by `(cell_id, resolution)` using `ALTER TABLE ... ADD COLUMN` + `UPDATE ... FROM`. Any dataset that can be mapped to a latitude/longitude or polygon can be added the same way. See `lodes.py` for a complete example.

## Project Structure

```
geo-llm/
├── src/
│   ├── config.py        # Region config: BBOX from .env, county FIPS via TIGERweb
│   ├── ingest.py        # Overture Maps → H3 cells → DuckDB
│   ├── acs.py  # Census TIGER block groups + ACS demographics → DuckDB
│   ├── lodes.py         # LEHD LODES job counts → DuckDB
│   ├── gtfs.py          # GTFS transit (Mobility Database discovery) → DuckDB
│   ├── api.py           # FastAPI — POST /query endpoint
│   └── db.py            # DuckDB + spatial extension helpers
├── frontend/
│   └── index.html       # MapLibre GL map + draw UI + sidebar
├── data/
│   ├── cell_store.duckdb
│   ├── lodes/           # Cached LODES WAC CSV + TIGER tabblock20 shapefiles
│   ├── acs/             # Cached TIGER BG shapefiles
│   └── gtfs/            # Cached GTFS zips
└── .env                 # ANTHROPIC_API_KEY, BBOX
```

## Running

```bash
source .venv/bin/activate
uvicorn src.api:app --reload --port 8000
```

Open `http://localhost:8000`, click **Draw polygon**, place points, double-click to finish, then hit **Ask**.

## Pipeline

Run these once (in order) to build the cell store from scratch.

### 1. Ingest — Overture Maps

```bash
python -u src/ingest.py                          # auto-detect latest release
python -u src/ingest.py --release 2026-03-18.0  # pin a specific release
```

Queries Overture Maps Parquet directly from S3 (places, buildings, roads, land use) without downloading files. Assigns each feature to H3 cells at r5/r7/r9, aggregates per cell, filters to the configured bounding box, pre-computes k1/k2 neighbor arrays, and writes to `cell_store.duckdb`.

### 2. Demographics — Census ACS

```bash
python -u src/acs.py
```

Downloads Census TIGER 2020 block group polygon geometries, fetches ACS 2023 5-year estimates from the Census API for all counties in the configured region, and joins demographic fields to `cell_summaries` by H3 cell.

Each block group is intersected with H3 cells using DuckDB spatial. Each cell accumulates a weighted sum of values from all overlapping block groups, weighted by `intersection_area / block_group_area`. Count fields (population) are summed; rate fields (renter rate, transit rate, poverty rate) are derived from accumulated raw counts; median fields (income, home value) use a population-weighted average. This avoids the "last write wins" error that would occur at coarser resolutions where many block groups overlap a single cell.

### 3. Jobs — LEHD LODES

```bash
python -u src/lodes.py             # uses states derived from BBOX
python -u src/lodes.py --year 2020 # pin a data year (default: 2021)
```

Downloads LODES8 Workplace Area Characteristics for all states intersecting the configured bbox and joins each census block's job counts to H3 cells using TIGER 2020 `tabblock20` block centroid coordinates (`INTPTLAT20` / `INTPTLON20`). Job counts are kept at block level (no block group rollup) — census blocks (~0.02 km²) are smaller than all three H3 resolutions, so centroid assignment is essentially exact. Block shapefiles are cached in `data/lodes/` (~20–400 MB per state, downloaded once).

### 4. Transit — GTFS

```bash
python -u src/gtfs.py                 # discover feeds + download + enrich
python -u src/gtfs.py --skip-download # use cached zip files
```

Auto-discovers GTFS feeds overlapping the configured bbox via the [Mobility Database](https://mobilitydatabase.org/) GCS bucket — lists feeds by state-name prefix, fetches per-feed JSON metadata from GitHub for bbox filtering, then downloads matching feeds. Downloads and parses each feed, assigns stops to H3 cells, and aggregates weekly trip counts, route names, and service types per cell. Add entries to `MANUAL_FEEDS` in `gtfs.py` to supplement or override discovered feeds.

## Cell Store Schema

Each row in `cell_summaries` represents one H3 cell at one resolution.

**Core (Overture Maps)**

| Column | Description |
|---|---|
| `cell_id` | H3 cell ID string |
| `resolution` | 5, 7, or 9 |
| `parent_id` | Parent cell at next coarser resolution |
| `center_lat` / `center_lon` | Cell center coordinates |
| `k1_neighbors` | JSON — ring-1 adjacent cell IDs |
| `k2_neighbors` | JSON — ring-2 neighbor cell IDs |
| `place_count` | Overture place count |
| `top_category` | Most common place category |
| `categories` | JSON — place counts by category |
| `notable_places` | JSON — up to 5 named places by Overture confidence score |
| `building_count` | Building count |
| `avg_height` | Average building height (m) |
| `avg_floors` | Average building floors |
| `building_class` | JSON — building counts by class |
| `road_count` | Road segment count |
| `road_classes` | JSON — road counts by class |
| `dominant_road` | Most common road class |
| `has_major_road` | Boolean — motorway / trunk / primary present |
| `dominant_land_use` | Most common Overture land use class |
| `land_uses` | JSON — land use counts by class |

**Demographics (ACS)**

| Column | Description |
|---|---|
| `acs_pop` | Total population |
| `acs_median_income` | Median household income |
| `acs_median_home_value` | Median home value |
| `acs_renter_rate` | Share of renter-occupied housing |
| `acs_transit_rate` | Share of workers commuting by transit |
| `acs_poverty_rate` | Share below poverty line |

**Jobs (LODES)**

| Column | Description |
|---|---|
| `jobs_total` | Total jobs located in cell |
| `jobs_retail` | Retail trade jobs |
| `jobs_office` | Finance / professional / info / education jobs |
| `jobs_industrial` | Construction / manufacturing / wholesale / transport jobs |
| `jobs_food` | Accommodation and food service jobs |
| `jobs_healthcare` | Health care and social assistance jobs |
| `jobs_public` | Public administration jobs |
| `dominant_sector` | Sector with the most jobs in the cell |

**Transit (GTFS)**

| Column | Description |
|---|---|
| `transit_stop_count` | Distinct stop count in cell |
| `transit_route_types` | JSON — GTFS route type codes present |
| `transit_route_names` | JSON — route short names serving cell |
| `transit_has_rail` | Boolean — any rail/subway service |
| `transit_has_bus` | Boolean — any bus service |
| `transit_weekly_trips` | Approximate weekly departures from cell stops |

## Resolution Auto-selection

The API picks resolution based on the drawn polygon's size (measured by r7 cell count):

| r7 cells in polygon | Resolution used | Typical cell area |
|---|---|---|
| > 300 | r5 | ~250 km² |
| 31–300 | r7 | ~5 km² |
| ≤ 30 | r9 | ~0.1 km² |

Falls back to a coarser resolution if no rows are found at the selected one.

## Query API

```
POST /query
{
  "polygon": <GeoJSON Polygon>,
  "question": "Describe this area.",
  "resolution": null   // optional override
}

→ {
  "answer": "...",
  "cells": ["87abc...", ...],
  "resolution": 9,
  "cell_count": 14
}

GET /cells?ids=id1,id2,...
→ [{ ...raw cell rows... }]
```

## LLM Context Format

Cell data is passed to Claude as a JSON array (up to 50 cells). Each object contains all columns from `cell_summaries` — land use, places, buildings, roads, demographics, transit, and jobs — exactly as stored. The model is prompted to synthesize across all cells in plain prose.

## Design Notes

**Why no pre-generated summaries?**
Pre-generating for all active cells at r7 (~1,900 cells for a metro region) and r9 (~34K cells) is expensive and most cells are never queried. On-demand generation at ~$0.001/query is far cheaper and allows question-specific responses.

**Why no spatial database?**
H3 cell IDs are string keys. All spatial relationships (neighbors, parent/child hierarchy) are pre-computed at ingestion and stored as columns. Query time is a plain `WHERE cell_id IN (...)` — no PostGIS, no geometry processing at runtime.

**Why H3 intersection instead of containment?**
`h3.geo_to_cells` uses center-containment by default, which misses edge-straddling cells for small polygons. The API also includes the cell containing each boundary vertex, capturing all overlapping cells regardless of where their centers fall.

**Two transit signals**
`acs_transit_rate` measures resident behavior (ACS commuter survey). `transit_stop_count` / `transit_weekly_trips` measure infrastructure supply (GTFS). High supply with low use suggests underutilized service; low supply with moderate use suggests constrained demand.

**Jobs vs. places**
Overture `place_count` reflects commercial activity density (restaurants, shops, offices). LODES `jobs_total` reflects employment — a large office park may have few Overture places but thousands of jobs. Using both together distinguishes job centers, retail corridors, and bedroom communities.

**Spatial interpolation for census data**
LODES WAC data originates at census block level (~0.02 km²) and is joined at that granularity — no block-group rollup. ACS data is only available at block group level (~1–2 km²), so `acs.py` uses DuckDB spatial areal interpolation (`ST_Intersection` area weighting) to distribute each block group's values proportionally across the H3 cells it overlaps. Both approaches avoid assigning an entire polygon's value to whichever cell contains its centroid, which would misplace jobs and population at r9 (~0.1 km²).
