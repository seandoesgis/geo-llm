from __future__ import annotations

import duckdb


def make_spatial_con() -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB connection with httpfs and spatial extensions loaded."""
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial;")
    return con
