"""
Region configuration — set BBOX in .env to target a different area.

  BBOX=xmin,ymin,xmax,ymax   (WGS84 decimal degrees)

All county and state FIPS codes are derived automatically from BBOX via
the Census TIGERweb REST API, so no manual county lists are needed.

LODES_YEAR: most recent year available for all states is 2021.
  Check https://lehd.ces.census.gov/data/lodes/LODES8/ for newer releases.
"""

from __future__ import annotations

import os
from functools import lru_cache

import requests
from dotenv import load_dotenv

load_dotenv()

# ── BBOX — read from .env, fall back to Philadelphia metro ────────────────────
def _parse_bbox(raw: str) -> dict[str, float]:
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"BBOX must be 'xmin,ymin,xmax,ymax', got: {raw!r}")
    return {"xmin": parts[0], "ymin": parts[1], "xmax": parts[2], "ymax": parts[3]}


_DEFAULT_BBOX = "-76.464844,39.266284,-74.146729,40.826280"
BBOX: dict[str, float] = _parse_bbox(os.getenv("BBOX", _DEFAULT_BBOX))

LODES_YEAR: str = os.getenv("LODES_YEAR", "2021")

# ── Census TIGERweb county discovery ─────────────────────────────────────────
_TIGERWEB = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services"
    "/TIGERweb/tigerWMS_Current/MapServer/82/query"
)


@lru_cache(maxsize=1)
def get_counties_in_bbox(
    xmin: float = BBOX["xmin"],
    xmax: float = BBOX["xmax"],
    ymin: float = BBOX["ymin"],
    ymax: float = BBOX["ymax"],
) -> dict[str, list[str]]:
    """
    Return all counties whose geometry intersects the bbox, as a
    {state_fips: [county_fips, ...]} dict. Result is cached per process.
    """
    print("  Discovering counties in bbox via Census TIGERweb...", end="", flush=True)
    resp = requests.get(
        _TIGERWEB,
        params={
            "geometry":       f"{xmin},{ymin},{xmax},{ymax}",
            "geometryType":   "esriGeometryEnvelope",
            "inSR":           "4326",
            "spatialRel":     "esriSpatialRelIntersects",
            "outFields":      "STATE,COUNTY,NAME",
            "returnGeometry": "false",
            "f":              "json",
        },
        timeout=30,
        headers={"User-Agent": "geo-llm/1.0"},
    )
    resp.raise_for_status()

    counties: dict[str, list[str]] = {}
    for feature in resp.json().get("features", []):
        attrs  = feature["attributes"]
        state  = str(attrs["STATE"]).zfill(2)
        county = str(attrs["COUNTY"]).zfill(3)
        counties.setdefault(state, []).append(county)

    total = sum(len(v) for v in counties.values())
    print(f" {total} counties across {len(counties)} state(s)")
    return counties
