#!/usr/bin/env python3
"""
Schema inspection — verify Overture column names before running the full pipeline.
Prints column names, dtypes, and record counts for the bbox region.

Usage:
    python src/inspect.py
"""
import duckdb

RELEASE = "2026-03-18.0"
S3_BASE = f"s3://overturemaps-us-west-2/release/{RELEASE}"
BBOX = {"xmin": -75.6, "xmax": -74.5, "ymin": 39.7, "ymax": 40.6}

THEMES = {
    "places":    f"{S3_BASE}/theme=places/type=place/*",
    "land_use":  f"{S3_BASE}/theme=base/type=land_use/*",
    "buildings": f"{S3_BASE}/theme=buildings/type=building/*",
    "transport": f"{S3_BASE}/theme=transportation/type=segment/*",
}

def connect():
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute("SET s3_region='us-west-2';")
    con.execute("SET enable_http_metadata_cache=true;")
    return con

def inspect(con, label, path):
    print(f"\n{'─'*60}")
    print(f"  {label}")
    print(f"  {path}")
    print(f"{'─'*60}")

    # Schema
    try:
        cols = con.execute(
            f"SELECT * FROM read_parquet('{path}', hive_partitioning=false) LIMIT 0"
        ).description
        print("  Columns:")
        for c in cols:
            print(f"    {c[0]:40s} {c[1]}")
    except Exception as e:
        print(f"  Schema error: {e}")
        return

    # Count in bbox
    try:
        n = con.execute(f"""
            SELECT COUNT(*) FROM read_parquet('{path}', hive_partitioning=false)
            WHERE bbox.xmin > {BBOX['xmin']} AND bbox.xmax < {BBOX['xmax']}
              AND bbox.ymin > {BBOX['ymin']} AND bbox.ymax < {BBOX['ymax']}
        """).fetchone()[0]
        print(f"\n  Records in bbox: {n:,}")
    except Exception as e:
        print(f"  Count error: {e}")

    # Sample row
    try:
        row = con.execute(f"""
            SELECT * FROM read_parquet('{path}', hive_partitioning=false)
            WHERE bbox.xmin > {BBOX['xmin']} AND bbox.xmax < {BBOX['xmax']}
              AND bbox.ymin > {BBOX['ymin']} AND bbox.ymax < {BBOX['ymax']}
            LIMIT 1
        """).df()
        print("\n  Sample row:")
        for col in row.columns:
            val = row[col].iloc[0]
            val_str = str(val)[:120]
            print(f"    {col:40s} {val_str}")
    except Exception as e:
        print(f"  Sample error: {e}")

def main():
    print(f"=== Overture Schema Inspection ===")
    print(f"Release: {RELEASE}")
    print(f"BBox:    {BBOX}")

    con = connect()
    for label, path in THEMES.items():
        inspect(con, label, path)
    con.close()
    print("\nDone.")

if __name__ == "__main__":
    main()
