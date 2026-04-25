#!/usr/bin/env python3
"""
LEHD LODES enrichment — runs after ingest.py.

Downloads LODES8 WAC (Workplace Area Characteristics) files from the Census
LEHD server and aggregates job counts by H3 cell.

Sources:
  WAC:         https://lehd.ces.census.gov/data/lodes/LODES8/{state}/wac/
  Block cents: https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/

Strategy:
  1. Download WAC CSV.GZ per state — job counts at census block level (15-digit GEOID)
  2. Download TIGER 2020 tabblock shapefiles and extract INTPTLAT20/INTPTLON20 centroids
  3. Join WAC blocks to centroids — no BG rollup; census blocks (~0.02 km²) are smaller
     than all three H3 resolutions used here, so centroid assignment is essentially exact
  4. Assign each block to its H3 cell at each resolution
  5. Sum job counts per cell, derive dominant sector
  6. Write to cell_summaries

Adds columns to cell_summaries:
  jobs_total       - total jobs in cell
  jobs_retail      - retail trade (CNS07)
  jobs_office      - finance/professional/info/education (CNS09-13, CNS15)
  jobs_industrial  - construction/manufacturing/wholesale/transport (CNS04-06, CNS08)
  jobs_food        - accommodation & food services (CNS18)
  jobs_healthcare  - health care & social assistance (CNS16)
  jobs_public      - public administration (CNS20)
  dominant_sector  - sector with the most jobs in the cell

Usage:
    python src/lodes.py
    python src/lodes.py --state-fips 42 34 --year 2021
    python src/lodes.py --state-fips 06 --year 2021  # California
"""

from __future__ import annotations

import argparse
import gzip
import zipfile
from pathlib import Path

import duckdb
import h3
import pandas as pd
import requests

from config import BBOX, LODES_YEAR, get_counties_in_bbox
from db import make_spatial_con

DB_PATH   = Path("data/cell_store.duckdb")
CACHE_DIR = Path("data/lodes")
RESS      = [5, 7, 9]

LODES_BASE         = "https://lehd.ces.census.gov/data/lodes/LODES8"
TIGER_TABBLOCK_URL = "https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20"

FIPS_TO_ABBR: dict[str, str] = {
    "01": "al", "02": "ak", "04": "az", "05": "ar", "06": "ca",
    "08": "co", "09": "ct", "10": "de", "11": "dc", "12": "fl",
    "13": "ga", "15": "hi", "16": "id", "17": "il", "18": "in",
    "19": "ia", "20": "ks", "21": "ky", "22": "la", "23": "me",
    "24": "md", "25": "ma", "26": "mi", "27": "mn", "28": "ms",
    "29": "mo", "30": "mt", "31": "ne", "32": "nv", "33": "nh",
    "34": "nj", "35": "nm", "36": "ny", "37": "nc", "38": "nd",
    "39": "oh", "40": "ok", "41": "or", "42": "pa", "44": "ri",
    "45": "sc", "46": "sd", "47": "tn", "48": "tx", "49": "ut",
    "50": "vt", "51": "va", "53": "wa", "54": "wv", "55": "wi",
    "56": "wy",
}

# LODES WAC column → sector group.
# Full NAICS mapping: https://lehd.ces.census.gov/data/lodes/LODES8/LODESTechDoc8.1.pdf
SECTOR_GROUPS: dict[str, list[str]] = {
    "retail":     ["CNS07"],
    "office":     ["CNS09", "CNS10", "CNS11", "CNS12", "CNS13", "CNS15"],
    "industrial": ["CNS04", "CNS05", "CNS06", "CNS08"],
    "food":       ["CNS18"],
    "healthcare": ["CNS16"],
    "public":     ["CNS20"],
}
WAC_COLS = ["C000"] + [c for cols in SECTOR_GROUPS.values() for c in cols]


# ── Download helpers ──────────────────────────────────────────────────────────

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


# ── Step 1: LODES WAC at block level ─────────────────────────────────────────

def load_wac(state_fips: str, year: str) -> pd.DataFrame | None:
    abbr = FIPS_TO_ABBR.get(state_fips)
    if not abbr:
        print(f"  Unknown FIPS {state_fips!r} — skipping")
        return None

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"{abbr}_wac_S000_JT00_{year}.csv.gz"
    dest  = CACHE_DIR / fname
    url   = f"{LODES_BASE}/{abbr}/wac/{fname}"

    if not _download(url, dest, f"WAC {abbr.upper()} {year}"):
        return None

    with gzip.open(dest, "rt") as f:
        df = pd.read_csv(f, dtype={"w_geocode": str})

    keep = ["w_geocode"] + [c for c in WAC_COLS if c in df.columns]
    df = df[keep].copy()
    print(f"  WAC {abbr.upper()}: {len(df):,} census blocks with jobs")
    return df


# ── Step 2: TIGER tabblock20 block centroids ──────────────────────────────────

def load_block_centroids(state_fips: str) -> pd.DataFrame | None:
    """
    Download TIGER 2020 tabblock shapefile and extract INTPTLAT20/INTPTLON20
    internal-point coordinates (~20-410 MB/state, cached after first run).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    zip_name = f"tl_2020_{state_fips}_tabblock20.zip"
    zip_path = CACHE_DIR / zip_name
    extract  = CACHE_DIR / f"tabblock_{state_fips}"
    url      = f"{TIGER_TABBLOCK_URL}/{zip_name}"

    if not _download(url, zip_path, f"TIGER tabblock20 {state_fips}"):
        return None

    shp_path = extract / f"tl_2020_{state_fips}_tabblock20.shp"
    if not shp_path.exists():
        extract.mkdir(exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract)

    try:
        con = make_spatial_con()
        df = con.execute(f"""
            SELECT GEOID20                    AS block_geoid,
                   CAST(INTPTLAT20 AS DOUBLE) AS lat,
                   CAST(INTPTLON20 AS DOUBLE) AS lon
            FROM ST_Read('{shp_path}')
        """).fetchdf()
        con.close()
    except Exception as exc:
        print(f"  TIGER tabblock20 {state_fips}: read failed — {exc}")
        return None

    print(f"  TIGER tabblock20 {state_fips}: {len(df):,} census blocks")
    return df


# ── Step 3: Assign H3, aggregate per cell ────────────────────────────────────

def build_job_cells(state_fips_list: list[str], year: str) -> pd.DataFrame:
    wac_frames: list[pd.DataFrame] = []
    centroid_frames: list[pd.DataFrame] = []

    for fips in state_fips_list:
        wac = load_wac(fips, year)
        centroids = load_block_centroids(fips)
        if wac is not None:
            wac_frames.append(wac)
        if centroids is not None:
            centroid_frames.append(centroids)

    if not wac_frames or not centroid_frames:
        print("  Missing WAC or centroid data — nothing to build.")
        return pd.DataFrame()

    wac_df  = pd.concat(wac_frames, ignore_index=True)
    cent_df = pd.concat(centroid_frames, ignore_index=True)

    merged = wac_df.merge(cent_df, left_on="w_geocode", right_on="block_geoid", how="inner")
    print(f"  Joined: {len(merged):,} census blocks with jobs + centroids")

    records: list[dict] = []

    for res in RESS:
        print(f"  Building r{res} job cells...")
        merged[f"h3r{res}"] = [
            h3.latlng_to_cell(lat, lon, res)
            for lat, lon in zip(merged["lat"], merged["lon"])
        ]

        agg_cols = {c: "sum" for c in WAC_COLS if c in merged.columns}
        cell_agg = (
            merged.groupby(f"h3r{res}")
            .agg(agg_cols)
            .reset_index()
            .rename(columns={f"h3r{res}": "cell_id"})
        )

        for _, row in cell_agg.iterrows():
            sector_totals = {
                name: int(sum(row.get(c, 0) for c in cols))
                for name, cols in SECTOR_GROUPS.items()
            }
            dominant = (
                max(sector_totals, key=sector_totals.get)
                if any(sector_totals.values()) else None
            )
            records.append({
                "cell_id":          row["cell_id"],
                "resolution":       res,
                "jobs_total":       int(row.get("C000", 0)),
                "jobs_retail":      sector_totals["retail"],
                "jobs_office":      sector_totals["office"],
                "jobs_industrial":  sector_totals["industrial"],
                "jobs_food":        sector_totals["food"],
                "jobs_healthcare":  sector_totals["healthcare"],
                "jobs_public":      sector_totals["public"],
                "dominant_sector":  dominant,
            })

        print(f"    r{res}: {len(cell_agg):,} cells with jobs")

    return pd.DataFrame(records)


# ── Persist ───────────────────────────────────────────────────────────────────

def _add_col_if_missing(con: duckdb.DuckDBPyConnection, col: str, dtype: str):
    existing = [r[0] for r in con.execute("DESCRIBE cell_summaries").fetchall()]
    if col not in existing:
        con.execute(f"ALTER TABLE cell_summaries ADD COLUMN {col} {dtype}")


def enrich_jobs(con: duckdb.DuckDBPyConnection, df: pd.DataFrame):
    if df.empty:
        print("  No job data to write.")
        return

    con.register("_jobs", df)
    schema = [
        ("jobs_total",      "INTEGER"),
        ("jobs_retail",     "INTEGER"),
        ("jobs_office",     "INTEGER"),
        ("jobs_industrial", "INTEGER"),
        ("jobs_food",       "INTEGER"),
        ("jobs_healthcare", "INTEGER"),
        ("jobs_public",     "INTEGER"),
        ("dominant_sector", "VARCHAR"),
    ]
    for col, dtype in schema:
        _add_col_if_missing(con, col, dtype)

    con.execute("""
        UPDATE cell_summaries cs
        SET jobs_total      = j.jobs_total,
            jobs_retail     = j.jobs_retail,
            jobs_office     = j.jobs_office,
            jobs_industrial = j.jobs_industrial,
            jobs_food       = j.jobs_food,
            jobs_healthcare = j.jobs_healthcare,
            jobs_public     = j.jobs_public,
            dominant_sector = j.dominant_sector
        FROM _jobs j
        WHERE cs.cell_id = j.cell_id AND cs.resolution = j.resolution
    """)
    con.unregister("_jobs")

    updated = con.execute(
        "SELECT COUNT(*) FROM cell_summaries WHERE jobs_total > 0"
    ).fetchone()[0]
    print(f"  cell_summaries: {updated:,} cells now have job data")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Enrich cell store with LODES job data")
    parser.add_argument("--year", default=LODES_YEAR,
                        help=f"LODES data year (default: {LODES_YEAR})")
    args = parser.parse_args()

    counties   = get_counties_in_bbox(**BBOX)
    state_fips = list(counties.keys())

    print("=== LODES Job Enrichment ===\n")
    print(f"States : {state_fips}")
    print(f"Year   : {args.year}\n")

    print("Step 1/2: Downloading LODES WAC + TIGER tabblock20 block centroids...")
    job_cells = build_job_cells(state_fips, args.year)
    print()

    if job_cells.empty:
        print("No job data built — exiting.")
        return

    print("Step 3: Writing to cell_summaries...")
    con = duckdb.connect(str(DB_PATH))
    enrich_jobs(con, job_cells)

    print("\n=== Spot-check ===")
    print(con.execute("""
        SELECT resolution,
               COUNT(*)                                   AS cells_with_jobs,
               SUM(jobs_total)                            AS total_jobs,
               ROUND(AVG(jobs_total)::numeric, 0)        AS avg_per_cell,
               MODE(dominant_sector)                      AS top_sector
        FROM cell_summaries
        WHERE jobs_total > 0
        GROUP BY resolution ORDER BY resolution
    """).df().to_string(index=False))

    con.close()
    print(f"\nDone → {DB_PATH}")


if __name__ == "__main__":
    main()
