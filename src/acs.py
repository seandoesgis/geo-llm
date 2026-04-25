#!/usr/bin/env python3
"""
ACS demographic enrichment — runs after ingest.py.

Fetches ACS 2023 5-year estimates from the Census API and joins them to
cell_summaries via Census TIGER/Line 2020 block group geometries.

Block group polygons are intersected with H3 cells using DuckDB spatial to
compute area weights. Each cell accumulates a weighted sum from all block
groups that overlap it:

  count columns (acs_pop):        sum(weight × bg_count)
  rate columns (renter/transit/poverty): derived from weighted raw counts
  median columns (income/home value): population-weighted average

This avoids the "last write wins" error of simple polygon-to-cells coverage
and gives cells near BG boundaries their correct proportional values.

Sources:
  ACS data:    https://api.census.gov/data/2023/acs/acs5
  BG geometry: https://www2.census.gov/geo/tiger/TIGER2020/BG/

Adds columns to cell_summaries:
  acs_pop               - total population
  acs_median_income     - median household income (pop-weighted avg across BGs)
  acs_median_home_value - median home value (unit-weighted avg across BGs)
  acs_renter_rate       - renter-occupied share
  acs_transit_rate      - transit commuter share
  acs_poverty_rate      - share below poverty line

Usage:
    python src/acs.py
    python src/acs.py --state-fips 42 34   # override states
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import duckdb
import h3
import pandas as pd
import requests

from config import BBOX, get_counties_in_bbox
from db import make_spatial_con

DB_PATH   = Path("data/cell_store.duckdb")
CACHE_DIR = Path("data/acs")
RESS      = [5, 7, 9]

ACS_URL      = "https://api.census.gov/data/2023/acs/acs5"
TIGER_BG_URL = "https://www2.census.gov/geo/tiger/TIGER2020/BG"

ACS_VARS = [
    "B01003_001E",  # total population
    "B19013_001E",  # median household income
    "B25001_001E",  # total housing units
    "B25003_002E",  # owner occupied
    "B25003_003E",  # renter occupied
    "B08301_001E",  # total workers commuting
    "B08301_010E",  # public transit commuters
    "B17001_002E",  # below poverty level
    "B17001_001E",  # poverty status universe
    "B25077_001E",  # median home value
]


def connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(DB_PATH))


# ── Step 1: Download TIGER block group geometries ─────────────────────────────

def _download(url: str, dest: Path, label: str) -> bool:
    if dest.exists():
        print(f"  {label}: cached")
        return True
    print(f"  {label}: downloading...", end="", flush=True)
    try:
        r = requests.get(url, timeout=120, headers={"User-Agent": "geo-llm/1.0"})
        r.raise_for_status()
        dest.write_bytes(r.content)
        print(f" {len(r.content) // 1024:,} KB")
        return True
    except Exception as exc:
        print(f" FAILED ({exc})")
        return False


def load_tiger_bg(state_fips: str) -> pd.DataFrame | None:
    """Return DataFrame with columns: geoid, geojson (GeoJSON geometry string)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    zip_name = f"tl_2020_{state_fips}_bg.zip"
    zip_path = CACHE_DIR / zip_name
    extract  = CACHE_DIR / f"bg_{state_fips}"
    url      = f"{TIGER_BG_URL}/{zip_name}"

    if not _download(url, zip_path, f"TIGER BG {state_fips}"):
        return None

    shp_path = extract / f"tl_2020_{state_fips}_bg.shp"
    if not shp_path.exists():
        extract.mkdir(exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract)

    try:
        con = make_spatial_con()
        df = con.execute(f"""
            SELECT GEOID AS geoid,
                   ST_AsGeoJSON(TRY_CAST(geom AS GEOMETRY)) AS geojson
            FROM ST_Read('{shp_path}')
        """).fetchdf()
        con.close()
    except Exception as exc:
        print(f"  TIGER BG {state_fips}: read failed — {exc}")
        return None

    print(f"  TIGER BG {state_fips}: {len(df):,} block groups")
    return df


# ── Step 2: Fetch ACS raw counts from Census API ──────────────────────────────

def fetch_acs(counties: dict[str, list[str]]) -> dict[str, dict]:
    """
    Fetch ACS 5-year estimates. Returns raw counts keyed by 12-digit BG GEOID
    so they can be area-weighted during cell accumulation.
    """
    print("  Fetching ACS attributes from Census API...")
    rows = []
    for state, county_list in counties.items():
        for county in county_list:
            resp = requests.get(ACS_URL, params={
                "get": "GEO_ID," + ",".join(ACS_VARS),
                "for": "block group:*",
                "in":  f"state:{state} county:{county}",
            }, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            headers = data[0]
            for row in data[1:]:
                rows.append(dict(zip(headers, row)))

    df = pd.DataFrame(rows)
    df["geoid"] = df["GEO_ID"].str[-12:]

    def safe(val):
        try:
            v = float(val)
            return None if v < 0 else v
        except Exception:
            return None

    lookup: dict[str, dict] = {}
    for _, row in df.iterrows():
        lookup[row["geoid"]] = {
            "pop":          safe(row["B01003_001E"]),
            "owner":        safe(row["B25003_002E"]),
            "renter":       safe(row["B25003_003E"]),
            "workers":      safe(row["B08301_001E"]),
            "transit":      safe(row["B08301_010E"]),
            "pov_universe": safe(row["B17001_001E"]),
            "pov_below":    safe(row["B17001_002E"]),
            "median_income":     safe(row["B19013_001E"]),
            "median_home_value": safe(row["B25077_001E"]),
        }

    print(f"  ACS: {len(lookup):,} block groups fetched")
    return lookup


# ── Step 3: H3 cell set from BG polygon ───────────────────────────────────────

def geojson_to_cells(geometry: dict, res: int) -> list[str]:
    """Convert a GeoJSON Polygon or MultiPolygon to H3 cells. Falls back to centroid."""
    gtype  = geometry.get("type")
    coords = geometry.get("coordinates", [])
    if not coords:
        return []
    try:
        if gtype == "Polygon":
            cells = list(h3.geo_to_cells(geometry, res))
            if not cells:
                ring = coords[0]
                lons = [pt[0] for pt in ring]
                lats = [pt[1] for pt in ring]
                cells = [h3.latlng_to_cell(sum(lats) / len(lats), sum(lons) / len(lons), res)]
            return cells
        elif gtype == "MultiPolygon":
            cells: set[str] = set()
            for poly_coords in coords:
                cells |= set(geojson_to_cells({"type": "Polygon", "coordinates": poly_coords}, res))
            return list(cells)
    except Exception:
        pass
    return []


# ── Step 4: Area weights via DuckDB spatial ───────────────────────────────────

def _bg_cell_weights(
    spatial_con: duckdb.DuckDBPyConnection,
    bg_geojson: str,
    cells: list[str],
) -> dict[str, float]:
    """
    For each H3 cell overlapping this BG, compute intersection_area / bg_area.
    Falls back to equal split (1/n) if the spatial computation fails.
    """
    if not cells:
        return {}

    cell_rows = []
    for cell_id in cells:
        boundary = h3.cell_to_boundary(cell_id)  # [(lat, lon), ...]
        ring = [[lon, lat] for lat, lon in boundary]
        ring.append(ring[0])  # close ring
        cell_rows.append({
            "cell_id":    cell_id,
            "cell_geojson": json.dumps({"type": "Polygon", "coordinates": [ring]}),
        })

    cells_df = pd.DataFrame(cell_rows)
    bg_df    = pd.DataFrame([{"bg_geojson": bg_geojson}])
    spatial_con.register("_wt_cells", cells_df)
    spatial_con.register("_wt_bg",    bg_df)

    try:
        result = spatial_con.execute("""
            SELECT
                c.cell_id,
                CASE
                    WHEN ST_Area(ST_GeomFromGeoJSON(b.bg_geojson)) > 0
                    THEN COALESCE(
                             ST_Area(ST_Intersection(
                                 ST_GeomFromGeoJSON(b.bg_geojson),
                                 ST_GeomFromGeoJSON(c.cell_geojson)
                             )),
                             0.0
                         ) / ST_Area(ST_GeomFromGeoJSON(b.bg_geojson))
                    ELSE 0.0
                END AS weight
            FROM _wt_cells c
            CROSS JOIN _wt_bg b
        """).fetchdf()
        weights = dict(zip(result["cell_id"], result["weight"]))
    except Exception:
        weights = {cell: 1.0 / len(cells) for cell in cells}
    finally:
        spatial_con.unregister("_wt_cells")
        spatial_con.unregister("_wt_bg")

    return weights


# ── Step 5: Build area-weighted ACS cells ────────────────────────────────────

def build_acs_cells(counties: dict[str, list[str]]) -> pd.DataFrame:
    state_fips_list = list(counties.keys())

    bg_frames: list[pd.DataFrame] = []
    for fips in state_fips_list:
        df = load_tiger_bg(fips)
        if df is not None:
            bg_frames.append(df)

    if not bg_frames:
        print("  No TIGER block group geometries loaded.")
        return pd.DataFrame()

    bg_df = pd.concat(bg_frames, ignore_index=True)
    acs_lookup = fetch_acs(counties)

    spatial_con = make_spatial_con()
    records: list[dict] = []

    for res in RESS:
        print(f"  Building r{res} ACS cells (area-weighted)...")

        # cell_id → accumulated raw counts
        accum: dict[str, dict] = {}

        for _, row in bg_df.iterrows():
            if row["geojson"] is None:
                continue
            raw = acs_lookup.get(row["geoid"])
            if not raw:
                continue
            try:
                geom = json.loads(row["geojson"])
            except Exception:
                continue

            cells = geojson_to_cells(geom, res)
            if not cells:
                continue

            weights = _bg_cell_weights(spatial_con, row["geojson"], cells)

            for cell, weight in weights.items():
                if weight <= 0:
                    continue
                a = accum.setdefault(cell, {
                    "pop": 0.0, "owner": 0.0, "renter": 0.0,
                    "workers": 0.0, "transit": 0.0,
                    "pov_below": 0.0, "pov_universe": 0.0,
                    "income_num": 0.0, "income_den": 0.0,
                    "home_val_num": 0.0, "home_val_den": 0.0,
                })

                pop   = raw["pop"]   or 0.0
                owner = raw["owner"] or 0.0
                rent  = raw["renter"] or 0.0

                a["pop"]          += weight * pop
                a["owner"]        += weight * owner
                a["renter"]       += weight * rent
                a["workers"]      += weight * (raw["workers"]      or 0.0)
                a["transit"]      += weight * (raw["transit"]      or 0.0)
                a["pov_below"]    += weight * (raw["pov_below"]    or 0.0)
                a["pov_universe"] += weight * (raw["pov_universe"] or 0.0)

                # Medians are averaged weighted by population / housing units
                if raw["median_income"] is not None:
                    a["income_num"] += weight * pop * raw["median_income"]
                    a["income_den"] += weight * pop
                if raw["median_home_value"] is not None:
                    units = owner + rent
                    a["home_val_num"] += weight * units * raw["median_home_value"]
                    a["home_val_den"] += weight * units

        for cell, a in accum.items():
            total_units = a["owner"] + a["renter"]
            records.append({
                "cell_id":   cell,
                "resolution": res,
                "acs_pop":
                    round(a["pop"]) if a["pop"] > 0 else None,
                "acs_median_income":
                    a["income_num"] / a["income_den"] if a["income_den"] > 0 else None,
                "acs_median_home_value":
                    a["home_val_num"] / a["home_val_den"] if a["home_val_den"] > 0 else None,
                "acs_renter_rate":
                    a["renter"] / total_units if total_units > 0 else None,
                "acs_transit_rate":
                    a["transit"] / a["workers"] if a["workers"] > 0 else None,
                "acs_poverty_rate":
                    a["pov_below"] / a["pov_universe"] if a["pov_universe"] > 0 else None,
            })

        print(f"    r{res}: {len(accum):,} cells with ACS data")

    spatial_con.close()
    return pd.DataFrame(records)


# ── Step 6: Merge into cell_summaries ─────────────────────────────────────────

def _add_col_if_missing(con: duckdb.DuckDBPyConnection, col: str, dtype: str):
    existing = [r[0] for r in con.execute("DESCRIBE cell_summaries").fetchall()]
    if col not in existing:
        con.execute(f"ALTER TABLE cell_summaries ADD COLUMN {col} {dtype}")


def enrich_cell_store(con: duckdb.DuckDBPyConnection, acs_df: pd.DataFrame):
    print("Step 6: Merging ACS into cell_summaries...")
    con.register("_acs", acs_df)

    cols = [
        ("acs_pop",               "DOUBLE"),
        ("acs_median_income",     "DOUBLE"),
        ("acs_median_home_value", "DOUBLE"),
        ("acs_renter_rate",       "DOUBLE"),
        ("acs_transit_rate",      "DOUBLE"),
        ("acs_poverty_rate",      "DOUBLE"),
    ]
    for col, dtype in cols:
        _add_col_if_missing(con, col, dtype)

    con.execute("""
        UPDATE cell_summaries cs
        SET acs_pop               = a.acs_pop,
            acs_median_income     = a.acs_median_income,
            acs_median_home_value = a.acs_median_home_value,
            acs_renter_rate       = a.acs_renter_rate,
            acs_transit_rate      = a.acs_transit_rate,
            acs_poverty_rate      = a.acs_poverty_rate
        FROM _acs a
        WHERE cs.cell_id = a.cell_id AND cs.resolution = a.resolution
    """)
    con.unregister("_acs")

    total  = con.execute("SELECT COUNT(*) FROM cell_summaries").fetchone()[0]
    acs_ct = con.execute("SELECT COUNT(*) FROM cell_summaries WHERE acs_pop IS NOT NULL").fetchone()[0]
    print(f"  {acs_ct:,} / {total:,} cells enriched with ACS data")


def main():
    parser = argparse.ArgumentParser(description="Enrich cell store with Census ACS demographics")
    parser.parse_args()

    print("=== ACS Demographic Enrichment ===\n")
    counties = get_counties_in_bbox(**BBOX)
    print(f"States : {list(counties.keys())}\n")

    print("Step 1/2/3: Downloading TIGER BG geometries + fetching ACS...")
    acs_df = build_acs_cells(counties)
    print()

    if acs_df.empty:
        print("No ACS data built — exiting.")
        return

    con = connect()
    enrich_cell_store(con, acs_df)

    print("\n=== Spot-check ===")
    print(con.execute("""
        SELECT resolution,
               COUNT(*)                                        AS cells,
               COUNT(acs_pop)                                  AS with_acs,
               ROUND(AVG(acs_median_income)::numeric, 0)       AS avg_income,
               ROUND(AVG(acs_transit_rate * 100)::numeric, 1)  AS avg_transit_pct
        FROM cell_summaries
        GROUP BY resolution ORDER BY resolution
    """).df().to_string(index=False))

    con.close()
    print(f"\nDone → {DB_PATH}")


if __name__ == "__main__":
    main()
