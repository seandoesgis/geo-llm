#!/usr/bin/env python3
"""
GTFS transit enrichment — runs after supplemental.py.

Downloads GTFS feeds for regional transit providers and summarizes
transit infrastructure per H3 cell:

  transit_stop_count     - # distinct stops in cell
  transit_route_types    - JSON list of unique GTFS route type codes
  transit_has_rail       - True if any stop serves rail/subway (type 0/1/2)
  transit_has_bus        - True if any stop serves bus (type 3)
  transit_weekly_trips   - approximate weekly departures serving the cell

GTFS route_type codes:
  0 = Tram / Light Rail
  1 = Subway / Metro
  2 = Rail (commuter / regional)
  3 = Bus
  4 = Ferry

Feed discovery: feeds are auto-discovered from the Mobility Database catalog
(https://mobilitydatabase.org/) by bounding box. MANUAL_FEEDS lets you add
feeds that aren't in the catalog or override broken URLs. Set a value to None
to suppress a discovered feed.

Usage:
    python src/gtfs.py                         # discover + download + enrich
    python src/gtfs.py --skip-download         # use cached zip files
    python src/gtfs.py --refresh-catalog       # force re-fetch MDB catalog
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import duckdb
import h3
import pandas as pd
import requests

# ── Config ────────────────────────────────────────────────────────────────────
DB_PATH   = Path("data/cell_store.duckdb")
GTFS_DIR  = Path("data/gtfs")
RESS      = [5, 7, 9]

from config import BBOX, get_counties_in_bbox

# Add feeds here to supplement or override discovered ones.
# Set a value to None to suppress a specific discovered feed by its key.
MANUAL_FEEDS: dict[str, str | None] = {}

TIMEOUT = 60  # seconds per download

# Mobility Database GCS bucket — publicly listable by state-name prefix
_MDB_GCS   = "https://storage.googleapis.com/storage/v1/b/mdb-latest/o"
_MDB_DL    = "https://storage.googleapis.com/storage/v1/b/mdb-latest/o/{name}?alt=media"
_MDB_META  = (
    "https://raw.githubusercontent.com/MobilityData/mobility-database-catalogs"
    "/main/catalogs/sources/gtfs/schedule/{stem}.json"
)

# 2-digit state FIPS → GCS prefix (Mobility Database uses full state names)
_FIPS_TO_PREFIX: dict[str, str] = {
    "01": "us-alabama", "02": "us-alaska", "04": "us-arizona",
    "05": "us-arkansas", "06": "us-california", "08": "us-colorado",
    "09": "us-connecticut", "10": "us-delaware", "11": "us-district-of-columbia",
    "12": "us-florida", "13": "us-georgia", "15": "us-hawaii",
    "16": "us-idaho", "17": "us-illinois", "18": "us-indiana",
    "19": "us-iowa", "20": "us-kansas", "21": "us-kentucky",
    "22": "us-louisiana", "23": "us-maine", "24": "us-maryland",
    "25": "us-massachusetts", "26": "us-michigan", "27": "us-minnesota",
    "28": "us-mississippi", "29": "us-missouri", "30": "us-montana",
    "31": "us-nebraska", "32": "us-nevada", "33": "us-new-hampshire",
    "34": "us-new-jersey", "35": "us-new-mexico", "36": "us-new-york",
    "37": "us-north-carolina", "38": "us-north-dakota", "39": "us-ohio",
    "40": "us-oklahoma", "41": "us-oregon", "42": "us-pennsylvania",
    "44": "us-rhode-island", "45": "us-south-carolina", "46": "us-south-dakota",
    "47": "us-tennessee", "48": "us-texas", "49": "us-utah",
    "50": "us-vermont", "51": "us-virginia", "53": "us-washington",
    "54": "us-west-virginia", "55": "us-wisconsin", "56": "us-wyoming",
}


# ── Mobility Database discovery ───────────────────────────────────────────────

def discover_feeds(bbox: dict) -> dict[str, str]:
    """
    Discover GTFS feeds from the Mobility Database GCS bucket.

    For each state overlapping the bbox, lists feed zips from the public
    mdb-latest bucket, fetches each feed's JSON metadata from GitHub to check
    its bounding box, and returns feeds that spatially overlap.

    Returns {feed_stem: gcs_download_url}.
    """
    counties   = get_counties_in_bbox(**bbox)
    state_fips = list(counties.keys())
    prefixes   = [_FIPS_TO_PREFIX[f] for f in state_fips if f in _FIPS_TO_PREFIX]

    # Collect candidate feed names from GCS
    candidates: list[str] = []
    for prefix in prefixes:
        try:
            r = requests.get(_MDB_GCS, params={"prefix": prefix, "fields": "items(name)"},
                             timeout=15, headers={"User-Agent": "geo-llm/1.0"})
            r.raise_for_status()
            items = r.json().get("items", [])
            candidates.extend(item["name"] for item in items)
        except Exception as exc:
            print(f"  GCS listing failed for {prefix}: {exc}")

    print(f"  {len(candidates)} candidate feeds across {len(prefixes)} state(s) — checking bbox...")

    # Fetch each feed's JSON metadata and filter by bbox overlap
    feeds: dict[str, str] = {}
    for name in candidates:
        stem = name.removesuffix(".zip")
        meta_url = _MDB_META.format(stem=stem)
        try:
            r = requests.get(meta_url, timeout=15, headers={"User-Agent": "geo-llm/1.0"})
            if r.status_code == 404:
                # No metadata — include anyway (can't filter)
                feeds[stem] = _MDB_DL.format(name=name)
                continue
            r.raise_for_status()
            meta = r.json()
        except Exception:
            feeds[stem] = _MDB_DL.format(name=name)
            continue

        # Skip feeds requiring authentication
        if meta.get("urls", {}).get("authentication_type", 0) != 0:
            continue

        # Bbox overlap check
        bb = meta.get("location", {}).get("bounding_box", {}) or {}
        max_lat = bb.get("maximum_latitude")
        min_lat = bb.get("minimum_latitude")
        max_lon = bb.get("maximum_longitude")
        min_lon = bb.get("minimum_longitude")
        if all(v is not None for v in (max_lat, min_lat, max_lon, min_lon)):
            if (max_lat < bbox["ymin"] or min_lat > bbox["ymax"] or
                max_lon < bbox["xmin"] or min_lon > bbox["xmax"]):
                continue  # no overlap

        dl_url = meta.get("urls", {}).get("latest") or _MDB_DL.format(name=name)
        feeds[stem] = dl_url

    print(f"  {len(feeds)} feed(s) overlap bbox")
    return feeds


# ── Download ──────────────────────────────────────────────────────────────────
def download_feed(name: str, url: str) -> Path | None:
    dest = GTFS_DIR / f"{name}.zip"
    print(f"  Downloading {name} … ", end="", flush=True)
    try:
        r = requests.get(url, timeout=TIMEOUT, headers={"User-Agent": "geo-llm/1.0"})
        r.raise_for_status()
        dest.write_bytes(r.content)
        kb = len(r.content) // 1024
        print(f"{kb:,} KB → {dest.name}")
        return dest
    except Exception as exc:
        print(f"SKIP ({exc})")
        return None


def ensure_feeds(feeds: dict[str, str], skip_download: bool) -> list[Path]:
    GTFS_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    for name, url in feeds.items():
        cached = GTFS_DIR / f"{name}.zip"
        if skip_download and cached.exists():
            print(f"  Using cached {cached.name}")
            paths.append(cached)
        elif cached.exists() and not skip_download:
            p = download_feed(name, url)
            if p:
                paths.append(p)
            else:
                print(f"    Falling back to cached {cached.name}")
                paths.append(cached)
        else:
            p = download_feed(name, url)
            if p:
                paths.append(p)

    return paths


# ── Parse GTFS ────────────────────────────────────────────────────────────────
def read_csv_from_zip(zf: zipfile.ZipFile, filename: str) -> pd.DataFrame | None:
    """Read a CSV from inside a GTFS zip. Returns None if file absent."""
    names = [n for n in zf.namelist() if n.endswith(filename)]
    if not names:
        return None
    with zf.open(names[0]) as f:
        return pd.read_csv(f, dtype=str, low_memory=False)


def _open_gtfs_zip(path: Path) -> list[zipfile.ZipFile]:
    """
    Return a list of ZipFile objects that contain GTFS CSVs.

    Handles two layouts:
    - Flat: stops.txt directly in the zip  (most providers)
    - Nested: the zip contains other *.zip files (SEPTA wraps bus/rail separately)
    """
    outer = zipfile.ZipFile(path)
    # Check if stops.txt is at the root
    if any(n.endswith("stops.txt") for n in outer.namelist()):
        return [outer]

    # Look for nested zips
    inner_zips: list[zipfile.ZipFile] = []
    for name in outer.namelist():
        if name.endswith(".zip"):
            data = outer.read(name)
            inner_zips.append(zipfile.ZipFile(io.BytesIO(data)))
    outer.close()

    if inner_zips:
        return inner_zips

    outer_reopen = zipfile.ZipFile(path)
    return [outer_reopen]  # fall back to outer even if stops.txt is absent


def _parse_single_zip(zf: zipfile.ZipFile) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Parse one GTFS zip; return (stops_df, stop_route_types_df) or None."""
    stops      = read_csv_from_zip(zf, "stops.txt")
    routes     = read_csv_from_zip(zf, "routes.txt")
    trips      = read_csv_from_zip(zf, "trips.txt")
    stop_times = read_csv_from_zip(zf, "stop_times.txt")
    calendar   = read_csv_from_zip(zf, "calendar.txt")

    if stops is None or routes is None or trips is None or stop_times is None:
        return None

    stops = stops[["stop_id", "stop_lat", "stop_lon"]].copy()
    stops["stop_lat"] = pd.to_numeric(stops["stop_lat"], errors="coerce")
    stops["stop_lon"] = pd.to_numeric(stops["stop_lon"], errors="coerce")
    stops = stops.dropna(subset=["stop_lat", "stop_lon"])

    routes["route_type"] = pd.to_numeric(routes["route_type"], errors="coerce").fillna(3).astype(int)
    route_type_map = routes.set_index("route_id")["route_type"].to_dict()

    # Route name: for rail (type 0/1/2) prefer long name (e.g. "Paoli/Thorndale Line")
    # over short code (e.g. "PAO"). For bus, short name (e.g. "44") is clearest.
    name_col = "route_short_name" if "route_short_name" in routes.columns else None
    long_col  = "route_long_name"  if "route_long_name"  in routes.columns else None
    def _route_name(row: pd.Series) -> str:
        rt = int(row.get("route_type", 3))
        short = str(row.get(name_col, "")).strip() if name_col else ""
        long  = str(row.get(long_col,  "")).strip() if long_col  else ""
        if rt in {0, 1, 2}:
            # Rail: prefer descriptive long name
            return long or short or str(row["route_id"])
        else:
            # Bus/ferry: prefer short number
            return short or long or str(row["route_id"])
    route_name_map = {row["route_id"]: _route_name(row) for _, row in routes.iterrows()}

    trips["route_type"] = trips["route_id"].map(route_type_map).fillna(3).astype(int)
    trips["route_name"] = trips["route_id"].map(route_name_map)
    trip_route_type = trips.set_index("trip_id")["route_type"].to_dict()
    trip_route_name = trips.set_index("trip_id")["route_name"].to_dict()

    service_weekly: dict[str, float] = {}
    if calendar is not None and not calendar.empty:
        day_cols = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        day_cols_present = [c for c in day_cols if c in calendar.columns]
        cal = calendar.copy()
        for c in day_cols_present:
            cal[c] = pd.to_numeric(cal[c], errors="coerce").fillna(0)
        cal["weekly_days"] = cal[day_cols_present].sum(axis=1)
        service_weekly = cal.set_index("service_id")["weekly_days"].to_dict()

    trip_service = trips.set_index("trip_id")["service_id"].to_dict()

    st = stop_times[["trip_id", "stop_id"]].drop_duplicates()
    st = st.copy()
    st["route_type"]  = st["trip_id"].map(trip_route_type).fillna(3).astype(int)
    st["route_name"]  = st["trip_id"].map(trip_route_name)
    st["service_id"]  = st["trip_id"].map(trip_service)
    st["weekly_days"] = st["service_id"].map(service_weekly).fillna(5)

    agg = (
        st.groupby(["stop_id", "route_type", "route_name"])["weekly_days"]
        .sum()
        .reset_index()
        .rename(columns={"weekly_days": "weekly_trips"})
    )
    return stops, agg


def parse_feed(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (stops_df, stop_route_types_df).

    Handles both flat GTFS zips and nested zips (e.g. SEPTA wraps
    bus and rail as separate inner zips).
    """
    sub_zips = _open_gtfs_zip(path)

    all_stops: list[pd.DataFrame] = []
    all_agg:   list[pd.DataFrame] = []

    for zf in sub_zips:
        result = _parse_single_zip(zf)
        zf.close()
        if result is not None:
            s, a = result
            all_stops.append(s)
            all_agg.append(a)

    if not all_stops:
        raise ValueError(f"GTFS zip {path.name} is missing required files in all sub-zips")

    return (
        pd.concat(all_stops, ignore_index=True).drop_duplicates("stop_id"),
        pd.concat(all_agg,   ignore_index=True),
    )


# ── Build cell aggregations ───────────────────────────────────────────────────
def build_transit_cells(feed_paths: list[Path]) -> pd.DataFrame:
    """
    Merge all feeds and produce per-(cell_id, resolution) transit summary.
    """
    all_stops_list: list[pd.DataFrame] = []
    all_agg_list:   list[pd.DataFrame] = []

    for path in feed_paths:
        try:
            stops, agg = parse_feed(path)
            all_stops_list.append(stops)
            all_agg_list.append(agg)
            print(f"  {path.stem}: {len(stops):,} stops, {len(agg):,} stop-route rows")
        except Exception as exc:
            print(f"  {path.stem}: parse error — {exc}")

    if not all_stops_list:
        print("  No feeds parsed — nothing to enrich.")
        return pd.DataFrame()

    stops_df = pd.concat(all_stops_list, ignore_index=True).drop_duplicates("stop_id")
    agg_df   = pd.concat(all_agg_list,   ignore_index=True)

    # Merge stop coords back onto aggregated rows
    stop_detail = agg_df.merge(
        stops_df[["stop_id", "stop_lat", "stop_lon"]], on="stop_id", how="left"
    ).dropna(subset=["stop_lat", "stop_lon"])

    records: list[dict] = []

    for res in RESS:
        print(f"  Building r{res} transit cells…")
        cell_stops:        dict[str, set]   = {}
        cell_route_types:  dict[str, set]   = {}
        cell_route_names:  dict[str, set]   = {}
        cell_weekly_trips: dict[str, float] = {}

        for _, row in stop_detail.iterrows():
            cell = h3.latlng_to_cell(float(row["stop_lat"]), float(row["stop_lon"]), res)
            stop_id    = row["stop_id"]
            rt         = int(row["route_type"])
            rname      = str(row["route_name"]) if pd.notna(row.get("route_name")) else ""
            wt         = float(row["weekly_trips"])

            if cell not in cell_stops:
                cell_stops[cell]        = set()
                cell_route_types[cell]  = set()
                cell_route_names[cell]  = set()
                cell_weekly_trips[cell] = 0.0

            cell_stops[cell].add(stop_id)
            cell_route_types[cell].add(rt)
            if rname:
                cell_route_names[cell].add(rname)
            cell_weekly_trips[cell] += wt

        for cell_id in cell_stops:
            rts   = sorted(cell_route_types[cell_id])
            names = sorted(cell_route_names[cell_id])
            records.append({
                "cell_id":              cell_id,
                "resolution":           res,
                "transit_stop_count":   len(cell_stops[cell_id]),
                "transit_route_types":  json.dumps(rts),
                "transit_route_names":  json.dumps(names),
                "transit_has_rail":     any(rt in {0, 1, 2} for rt in rts),
                "transit_has_bus":      any(rt == 3 for rt in rts),
                "transit_weekly_trips": int(cell_weekly_trips[cell_id]),
            })

        print(f"    r{res}: {len(cell_stops):,} cells with transit")

    return pd.DataFrame(records)


# ── Write to DuckDB ───────────────────────────────────────────────────────────
def add_col_if_missing(con: duckdb.DuckDBPyConnection, col: str, dtype: str):
    existing = [r[0] for r in con.execute("DESCRIBE cell_summaries").fetchall()]
    if col not in existing:
        con.execute(f"ALTER TABLE cell_summaries ADD COLUMN {col} {dtype}")


def enrich_transit(con: duckdb.DuckDBPyConnection, df: pd.DataFrame):
    if df.empty:
        print("  Nothing to write.")
        return

    con.register("_transit", df)

    add_col_if_missing(con, "transit_stop_count",   "INTEGER")
    add_col_if_missing(con, "transit_route_types",  "VARCHAR")
    add_col_if_missing(con, "transit_route_names",  "VARCHAR")
    add_col_if_missing(con, "transit_has_rail",     "BOOLEAN")
    add_col_if_missing(con, "transit_has_bus",      "BOOLEAN")
    add_col_if_missing(con, "transit_weekly_trips", "INTEGER")

    con.execute("""
        UPDATE cell_summaries cs
        SET transit_stop_count   = t.transit_stop_count,
            transit_route_types  = t.transit_route_types,
            transit_route_names  = t.transit_route_names,
            transit_has_rail     = t.transit_has_rail,
            transit_has_bus      = t.transit_has_bus,
            transit_weekly_trips = t.transit_weekly_trips
        FROM _transit t
        WHERE cs.cell_id = t.cell_id AND cs.resolution = t.resolution
    """)
    con.unregister("_transit")

    updated = con.execute(
        "SELECT COUNT(*) FROM cell_summaries WHERE transit_stop_count > 0"
    ).fetchone()[0]
    print(f"  cell_summaries: {updated:,} cells now have transit data")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true",
                        help="Use cached GTFS zips instead of re-downloading")
    args = parser.parse_args()

    print("=== GTFS Transit Enrichment ===\n")

    print("Step 1: Discovering feeds via Mobility Database…")
    feeds = discover_feeds(BBOX)

    # Apply manual overrides: None suppresses a discovered feed, a URL replaces it
    for name, url in MANUAL_FEEDS.items():
        if url is None:
            feeds.pop(name, None)
        else:
            feeds[name] = url

    if not feeds:
        print("  No feeds found — check BBOX or add entries to MANUAL_FEEDS.")
        return
    print()

    print("Step 2: Fetching GTFS feeds…")
    feed_paths = ensure_feeds(feeds, args.skip_download)
    if not feed_paths:
        print("No feeds available — exiting.")
        return
    print()

    print("Step 3: Parsing feeds and building H3 aggregations…")
    transit_df = build_transit_cells(feed_paths)
    print()

    print("Step 4: Writing to cell_summaries…")
    con = duckdb.connect(str(DB_PATH))
    enrich_transit(con, transit_df)

    # Spot check
    existing = [r[0] for r in con.execute("DESCRIBE cell_summaries").fetchall()]
    if "transit_stop_count" in existing:
        print("\n=== Spot-check ===")
        print(con.execute("""
            SELECT resolution,
                   COUNT(*) AS cells_with_transit,
                   SUM(CASE WHEN transit_has_rail THEN 1 ELSE 0 END) AS rail_cells,
                   SUM(CASE WHEN transit_has_bus  THEN 1 ELSE 0 END) AS bus_cells,
                   ROUND(AVG(transit_weekly_trips)::numeric, 0) AS avg_weekly_trips
            FROM cell_summaries
            WHERE transit_stop_count > 0
            GROUP BY resolution ORDER BY resolution
        """).df().to_string(index=False))

    con.close()
    print(f"\nDone → {DB_PATH}")


if __name__ == "__main__":
    main()
