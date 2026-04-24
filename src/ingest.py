#!/usr/bin/env python3
"""
geo-llm — Ingestion Pipeline
Overture Maps (latest release auto-detected via STAC) → H3 cell store

Region: Philadelphia metro + NJ suburbs
BBox for Overture query: xmin=-76.0, xmax=-74.3, ymin=39.5, ymax=40.6
Cells are filtered post-ingest to those intersecting the boundary polygon.

Phases:
  1. Extract places, land_use, buildings, transport from Overture S3 (bbox filter)
  2. Assign H3 cell IDs at resolutions 5, 7, 9
  3. Aggregate features per cell
  4. Filter cells to bounding box
  5. Pre-compute k1/k2 neighbor arrays
  6. Write to DuckDB cell store

Usage:
    python src/ingest.py                          # auto-detect latest release
    python src/ingest.py --release 2026-03-18.0  # pin a specific release
"""

import argparse
import json
from pathlib import Path

import duckdb
import h3
import pandas as pd
import requests

from config import BBOX

# ── Configuration ─────────────────────────────────────────────────────────────
STAC_URL = "https://stac.overturemaps.org/catalog.json"

# Set at runtime in main() after release is resolved
RELEASE  = None
S3_BASE  = None

RESS     = [5, 7, 9]
DB_PATH  = Path("data/cell_store.duckdb")
AREA_LABEL = {5: "~250 km²", 7: "~5 km²", 9: "~0.1 km²"}


def get_latest_release() -> str:
    """Fetch the latest Overture release tag from the STAC root catalog."""
    r = requests.get(STAC_URL, timeout=15, headers={"User-Agent": "geo-llm/1.0"})
    r.raise_for_status()
    data = r.json()
    if "latest" in data:
        return data["latest"]
    # Fallback: find the link flagged latest=true, href like "./2026-04-15.0/catalog.json"
    for link in data.get("links", []):
        if link.get("latest"):
            return link["href"].lstrip("./").split("/")[0]
    raise ValueError(f"Could not determine latest release from {STAC_URL}")

BBOX_FILTER = (
    f"bbox.xmin > {BBOX['xmin']} AND bbox.xmax < {BBOX['xmax']} "
    f"AND bbox.ymin > {BBOX['ymin']} AND bbox.ymax < {BBOX['ymax']}"
)

# ── DuckDB connection ─────────────────────────────────────────────────────────
def connect() -> duckdb.DuckDBPyConnection:
    DB_PATH.parent.mkdir(exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute("SET s3_region='us-west-2';")
    con.execute("SET enable_http_metadata_cache=true;")
    return con

# ── Phase 1: Extract raw features from S3 ────────────────────────────────────
def fetch_places(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Point features. bbox.xmin == bbox.xmax == lon for point geometry.
    Note: 'primary' is a reserved word — must be quoted in struct access.
    Uses basic_category (plain VARCHAR) with fallback to categories."primary".
    """
    path = f"{S3_BASE}/theme=places/type=place/*"
    sql = f"""
    SELECT
        id,
        names."primary"                                      AS name,
        COALESCE(basic_category, categories."primary")       AS category,
        COALESCE(confidence, 0.0)                            AS confidence,
        bbox.xmin                                            AS lon,
        bbox.ymin                                            AS lat
    FROM read_parquet('{path}', hive_partitioning=false)
    WHERE {BBOX_FILTER}
    """
    df = con.execute(sql).df()
    print(f"  places:    {len(df):>9,}")
    return df

def fetch_land_use(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Polygon features — centroid via bbox midpoint."""
    path = f"{S3_BASE}/theme=base/type=land_use/*"
    sql = f"""
    SELECT
        id,
        subtype,
        class,
        (bbox.xmin + bbox.xmax) / 2  AS lon,
        (bbox.ymin + bbox.ymax) / 2  AS lat
    FROM read_parquet('{path}', hive_partitioning=false)
    WHERE {BBOX_FILTER}
    """
    df = con.execute(sql).df()
    print(f"  land_use:  {len(df):>9,}")
    return df

def fetch_buildings(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Polygon features. Includes height/floors for density characterization."""
    path = f"{S3_BASE}/theme=buildings/type=building/*"
    sql = f"""
    SELECT
        id,
        class,
        subtype,
        height,
        num_floors,
        (bbox.xmin + bbox.xmax) / 2  AS lon,
        (bbox.ymin + bbox.ymax) / 2  AS lat
    FROM read_parquet('{path}', hive_partitioning=false)
    WHERE {BBOX_FILTER}
    """
    df = con.execute(sql).df()
    print(f"  buildings: {len(df):>9,}")
    return df

def fetch_transport(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Road segments only (subtype=road). Centroid via bbox midpoint."""
    path = f"{S3_BASE}/theme=transportation/type=segment/*"
    sql = f"""
    SELECT
        id,
        class,
        subtype,
        (bbox.xmin + bbox.xmax) / 2  AS lon,
        (bbox.ymin + bbox.ymax) / 2  AS lat
    FROM read_parquet('{path}', hive_partitioning=false)
    WHERE {BBOX_FILTER}
      AND subtype = 'road'
    """
    df = con.execute(sql).df()
    print(f"  transport: {len(df):>9,}")
    return df

# ── Phase 2: H3 cell assignment ───────────────────────────────────────────────
def assign_h3(df: pd.DataFrame, label: str) -> pd.DataFrame:
    lats = df.lat.tolist()
    lons = df.lon.tolist()
    for res in RESS:
        df[f"h3r{res}"] = [
            h3.latlng_to_cell(lat, lon, res)
            for lat, lon in zip(lats, lons)
        ]
    print(f"  {label}: H3 assigned at r{RESS}")
    return df

# ── Phase 3: Aggregate features per cell ─────────────────────────────────────
def agg_places(df: pd.DataFrame, res: int) -> pd.DataFrame:
    key = f"h3r{res}"
    rows = []
    for cell_id, g in df.groupby(key):
        mode = g.category.mode()
        notable = g.nlargest(5, "confidence")["name"].dropna().tolist()
        rows.append({
            "cell_id":        cell_id,
            "place_count":    len(g),
            "top_category":   mode.iloc[0] if not mode.empty else None,
            "categories":     json.dumps(g.category.value_counts().to_dict()),
            "notable_places": json.dumps(notable),
        })
    cols = ["cell_id", "place_count", "top_category", "categories", "notable_places"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)

def agg_land_use(df: pd.DataFrame, res: int) -> pd.DataFrame:
    key = f"h3r{res}"
    rows = []
    for cell_id, g in df.groupby(key):
        mode = g["class"].mode()
        rows.append({
            "cell_id":           cell_id,
            "land_use_count":    len(g),
            "dominant_land_use": mode.iloc[0] if not mode.empty else None,
            "land_uses":         json.dumps(g["class"].value_counts().to_dict()),
        })
    cols = ["cell_id", "land_use_count", "dominant_land_use", "land_uses"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)

def agg_buildings(df: pd.DataFrame, res: int) -> pd.DataFrame:
    key = f"h3r{res}"
    rows = []
    for cell_id, g in df.groupby(key):
        rows.append({
            "cell_id":         cell_id,
            "building_count":  len(g),
            "avg_height":      g.height.dropna().mean() if g.height.notna().any() else None,
            "avg_floors":      g.num_floors.dropna().mean() if g.num_floors.notna().any() else None,
            "building_class":  json.dumps(g["class"].value_counts().to_dict()),
        })
    cols = ["cell_id", "building_count", "avg_height", "avg_floors", "building_class"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)

def agg_transport(df: pd.DataFrame, res: int) -> pd.DataFrame:
    key = f"h3r{res}"
    rows = []
    # Road class hierarchy for "major road" detection
    major = {"motorway", "trunk", "primary"}
    for cell_id, g in df.groupby(key):
        mode = g["class"].mode()
        rows.append({
            "cell_id":          cell_id,
            "road_count":       len(g),
            "road_classes":     json.dumps(g["class"].value_counts().to_dict()),
            "dominant_road":    mode.iloc[0] if not mode.empty else None,
            "has_major_road":   bool(g["class"].isin(major).any()),
        })
    cols = ["cell_id", "road_count", "road_classes", "dominant_road", "has_major_road"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)

def build_cells(places: pd.DataFrame, land_use: pd.DataFrame,
                buildings: pd.DataFrame, transport: pd.DataFrame,
                res: int) -> pd.DataFrame:
    p  = agg_places(places, res)
    lu = agg_land_use(land_use, res)
    b  = agg_buildings(buildings, res)
    t  = agg_transport(transport, res)

    all_ids = pd.Series(
        pd.concat([p.cell_id, lu.cell_id, b.cell_id, t.cell_id]).unique(),
        name="cell_id"
    )
    df = (all_ids.to_frame()
                 .merge(p,  on="cell_id", how="left")
                 .merge(lu, on="cell_id", how="left")
                 .merge(b,  on="cell_id", how="left")
                 .merge(t,  on="cell_id", how="left"))

    df["place_count"]    = df["place_count"].fillna(0).astype(int)
    df["building_count"] = df["building_count"].fillna(0).astype(int)
    df["land_use_count"] = df["land_use_count"].fillna(0).astype(int)
    df["road_count"]     = df["road_count"].fillna(0).astype(int)
    df["has_major_road"] = df["has_major_road"].fillna(False).astype(bool)
    df["resolution"]     = res

    # Cell center
    centers = [h3.cell_to_latlng(h) for h in df.cell_id]
    df["center_lat"] = [c[0] for c in centers]
    df["center_lon"] = [c[1] for c in centers]

    # Parent cell at next coarser resolution in our set
    parent_res = {7: 5, 9: 7}
    if res in parent_res:
        pr = parent_res[res]
        df["parent_id"] = [h3.cell_to_parent(h, pr) for h in df.cell_id]
    else:
        df["parent_id"] = None

    return df

# ── Phase 4: Neighbor pre-computation ────────────────────────────────────────
def add_neighbors(df: pd.DataFrame) -> pd.DataFrame:
    k1_list, k2_list = [], []
    for h in df.cell_id:
        disk1 = set(h3.grid_disk(h, 1))
        disk2 = set(h3.grid_disk(h, 2))
        k1_list.append(json.dumps(sorted(disk1 - {h})))
        k2_list.append(json.dumps(sorted(disk2 - disk1)))
    df["k1_neighbors"] = k1_list
    df["k2_neighbors"] = k2_list
    return df

# ── Persist to DuckDB ─────────────────────────────────────────────────────────
def save(con: duckdb.DuckDBPyConnection, cells: pd.DataFrame):
    con.execute("DROP TABLE IF EXISTS cell_summaries")
    con.register("_cells", cells)
    con.execute("CREATE TABLE cell_summaries AS SELECT * FROM _cells")
    con.execute("CREATE INDEX idx_cell_id    ON cell_summaries(cell_id)")
    con.execute("CREATE INDEX idx_resolution ON cell_summaries(resolution)")
    con.execute("CREATE INDEX idx_parent     ON cell_summaries(parent_id)")
    con.unregister("_cells")
    print(f"  Saved {len(cells):,} rows → {DB_PATH}")

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release", default=None, metavar="TAG",
        help="Overture release tag (default: auto-detect latest from STAC)"
    )
    args = parser.parse_args()

    global RELEASE, S3_BASE
    if args.release:
        RELEASE = args.release
    else:
        print("Detecting latest Overture release from STAC...", end="", flush=True)
        RELEASE = get_latest_release()
        print(f" {RELEASE}")
    S3_BASE = f"s3://overturemaps-us-west-2/release/{RELEASE}"

    print("=== geo-llm — Ingestion ===")
    print(f"Release     : {RELEASE}")
    print(f"BBox        : {BBOX}")
    print(f"Resolutions : {RESS}")
    print()

    con = connect()

    # Phase 1 — fetch
    print("Phase 1: Fetching features from S3...")
    places    = fetch_places(con)
    land_use  = fetch_land_use(con)
    buildings = fetch_buildings(con)
    transport = fetch_transport(con)

    # Phase 2 — H3
    print("\nPhase 2: Assigning H3 cells...")
    places    = assign_h3(places,    "places")
    land_use  = assign_h3(land_use,  "land_use")
    buildings = assign_h3(buildings, "buildings")
    transport = assign_h3(transport, "transport")

    # Phase 3 + 4 — aggregate and neighbors per resolution
    print("\nPhase 3/4: Aggregating features + computing neighbors...")
    frames = []
    for res in RESS:
        print(f"  r{res}...")
        cf = build_cells(places, land_use, buildings, transport, res)
        cf = add_neighbors(cf)
        active = (cf.place_count > 0).sum()
        print(f"    {len(cf):,} cells  |  {active:,} with places")
        frames.append(cf)
    cells = pd.concat(frames, ignore_index=True)

    # Phase 5 — trim to cells whose centers fall within BBOX
    print("\nPhase 5: Trimming to BBOX...")
    before = len(cells)
    cells = cells[
        (cells.center_lat >= BBOX["ymin"]) & (cells.center_lat <= BBOX["ymax"]) &
        (cells.center_lon >= BBOX["xmin"]) & (cells.center_lon <= BBOX["xmax"])
    ].reset_index(drop=True)
    print(f"  {before:,} → {len(cells):,} cells within bbox")

    # Save
    print("\nSaving to DuckDB...")
    save(con, cells)

    # Stats
    print("\n=== Results ===")
    for res in RESS:
        sub = cells[cells.resolution == res]
        active = (sub.place_count > 0).sum()
        print(f"  r{res}: {len(sub):>7,} cells | {active:>6,} with places")

    con.close()
    print(f"\nCell store: {DB_PATH}")

if __name__ == "__main__":
    main()
