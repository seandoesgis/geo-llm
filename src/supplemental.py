#!/usr/bin/env python3
"""
ACS demographic enrichment — runs after ingest.py.

Fetches ACS 2023 5-year estimates from the Census API and joins them to
cell_summaries via Census TIGER/Line 2020 block group geometries.

Block group polygons are converted to H3 cells using geo_to_cells, so each
cell receives the ACS attributes of every block group it overlaps.

Sources:
  ACS data:    https://api.census.gov/data/2023/acs/acs5
  BG geometry: https://www2.census.gov/geo/tiger/TIGER2020/BG/

Adds columns to cell_summaries:
  acs_pop               - total population
  acs_median_income     - median household income
  acs_median_home_value - median home value
  acs_renter_rate       - renter-occupied share
  acs_transit_rate      - transit commuter share
  acs_poverty_rate      - share below poverty line

Usage:
    python src/supplemental.py
    python src/supplemental.py --state-fips 42 34   # override states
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


# ── Step 2: Fetch ACS from Census API ─────────────────────────────────────────

def fetch_acs(counties: dict[str, list[str]]) -> dict[str, dict]:
    """Fetch ACS 5-year estimates for all counties. Returns {geoid: {field: value}}."""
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
        pop   = safe(row["B01003_001E"])
        hu    = safe(row["B25001_001E"])
        owner = safe(row["B25003_002E"])
        rent  = safe(row["B25003_003E"])
        work  = safe(row["B08301_001E"])
        tran  = safe(row["B08301_010E"])
        pov_u = safe(row["B17001_001E"])
        pov_b = safe(row["B17001_002E"])
        lookup[row["geoid"]] = {
            "acs_pop":               pop,
            "acs_median_income":     safe(row["B19013_001E"]),
            "acs_median_home_value": safe(row["B25077_001E"]),
            "acs_renter_rate":       (rent / (owner + rent)) if owner and rent and (owner + rent) > 0 else None,
            "acs_transit_rate":      (tran / work) if tran and work and work > 0 else None,
            "acs_poverty_rate":      (pov_b / pov_u) if pov_b and pov_u and pov_u > 0 else None,
        }

    print(f"  ACS: {len(lookup):,} block groups fetched")
    return lookup


# ── Step 3: H3 cell assignment via polygon coverage ───────────────────────────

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


def build_acs_cells(counties: dict[str, list[str]]) -> pd.DataFrame:
    state_fips_list = list(counties.keys())

    # Download TIGER BG geometries for all states
    bg_frames: list[pd.DataFrame] = []
    for fips in state_fips_list:
        df = load_tiger_bg(fips)
        if df is not None:
            bg_frames.append(df)

    if not bg_frames:
        print("  No TIGER block group geometries loaded.")
        return pd.DataFrame()

    bg_df = pd.concat(bg_frames, ignore_index=True)

    # Fetch ACS attributes
    acs_lookup = fetch_acs(counties)

    records: list[dict] = []

    for res in RESS:
        print(f"  Building r{res} ACS cells...")
        cell_attrs: dict[str, dict] = {}

        for _, row in bg_df.iterrows():
            if row["geojson"] is None:
                continue
            acs = acs_lookup.get(row["geoid"])
            if not acs:
                continue
            try:
                geom = json.loads(row["geojson"])
            except Exception:
                continue
            for cell in geojson_to_cells(geom, res):
                cell_attrs[cell] = {"cell_id": cell, "resolution": res, **acs}

        print(f"    r{res}: {len(cell_attrs):,} cells with ACS data")
        records.extend(cell_attrs.values())

    return pd.DataFrame(records)


# ── Step 4: Merge into cell_summaries ─────────────────────────────────────────

def _add_col_if_missing(con: duckdb.DuckDBPyConnection, col: str, dtype: str):
    existing = [r[0] for r in con.execute("DESCRIBE cell_summaries").fetchall()]
    if col not in existing:
        con.execute(f"ALTER TABLE cell_summaries ADD COLUMN {col} {dtype}")


def enrich_cell_store(con: duckdb.DuckDBPyConnection, acs_df: pd.DataFrame):
    print("Step 4: Merging ACS into cell_summaries...")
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

    total = con.execute("SELECT COUNT(*) FROM cell_summaries").fetchone()[0]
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
