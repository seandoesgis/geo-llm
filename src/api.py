#!/usr/bin/env python3
from __future__ import annotations
"""
FastAPI backend for geo-llm queries.

POST /query
  body: { "polygon": <GeoJSON polygon>, "question": "...", "resolution": 7 }
  Returns: { "answer": "...", "cells": [...cell_ids...] }

GET /cells?ids=id1,id2,...
  Returns raw cell data for the given cell IDs.
"""

import json
from pathlib import Path
from typing import Optional

import duckdb
import h3
import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

DB_PATH = Path("data/cell_store.duckdb")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

claude = anthropic.Anthropic()


def get_db():
    return duckdb.connect(str(DB_PATH), read_only=True)


def polygon_to_cells_intersecting(polygon_geojson: dict, resolution: int) -> list[str]:
    """
    Return all H3 cells that intersect the polygon — not just those whose
    center falls inside (the default geo_to_cells behaviour).

    Strategy: take the center-containment set, then also grab the cell
    containing every boundary vertex. This captures all edge-straddling cells
    with no extra dependencies.
    """
    inner = set(h3.geo_to_cells(polygon_geojson, resolution))

    # Add cells containing each vertex of the outer ring
    for lng, lat in polygon_geojson["coordinates"][0]:
        inner.add(h3.latlng_to_cell(lat, lng, resolution))

    return list(inner)


def pick_resolution(polygon_geojson: dict) -> int:
    """Auto-select H3 resolution based on intersecting cell count at r7."""
    cells_r7 = polygon_to_cells_intersecting(polygon_geojson, 7)
    n = len(cells_r7)
    if n > 300:
        return 5
    if n > 30:
        return 7
    return 9


def polygon_to_cells(polygon_geojson: dict, resolution: int) -> list[str]:
    return polygon_to_cells_intersecting(polygon_geojson, resolution)


def fetch_cells(cell_ids: list[str]) -> list[dict]:
    if not cell_ids:
        return []
    con = get_db()
    placeholders = ", ".join(f"'{c}'" for c in cell_ids)
    rows = con.execute(f"""
        SELECT *
        FROM cell_summaries
        WHERE cell_id IN ({placeholders})
        ORDER BY place_count DESC NULLS LAST
    """).fetchall()
    cols = [d[0] for d in con.description]
    con.close()
    return [dict(zip(cols, r)) for r in rows]


def format_cells_for_llm(cells: list[dict]) -> str:
    if not cells:
        return "No data found for the selected area."
    sample = cells[:50]
    return f"Area data ({len(cells)} H3 cells, resolution {cells[0]['resolution']}):\n{json.dumps(sample, default=str)}"


SYSTEM_PROMPT = """\
You are a spatial analyst with deep knowledge of the Philadelphia metro area.
You are given structured spatial data describing land use, places, buildings, roads, and demographics for an area the user has drawn on a map.
Answer the user's question in plain prose — no markdown, no headers, no bullet points, no bold text.
Be specific and draw on all available data. Aim for 3-5 sentences.

Never mention cells, hexagons, grid squares, or any spatial indexing concepts. Speak only about the selected area, the neighborhood, or parts of the area (e.g. "the northern part of the selection", "near the center", "along the eastern edge"). Use cardinal directions and relative position to orient the reader within the drawn area.

Note on demographic data: ACS figures are derived from Census block groups and may not align perfectly with the drawn boundary. Population counts may be inflated — treat them as rough density indicators only and do not quote them as precise figures. Income, home value, and rates (renter, transit, poverty) are directionally reliable but may reflect adjacent areas near the boundary.

Note on transit data: Two independent signals are provided. "transit_rate" is the ACS commuter transit mode share — the share of workers who commute by transit, reflecting resident behavior. "transit_stop_count" and related fields are derived from GTFS feeds showing actual stop infrastructure: stop count, service types, route names, and approximate weekly departures. Use both together — high supply with low use suggests underutilized service; low supply with moderate use suggests constrained demand.

Note on job data: Job counts represent employment located within the area (not where workers live). Describe employment in general terms — sectors and relative scale — rather than citing specific figures. Use job composition alongside place counts and land use to characterize the area as a bedroom community, job center, mixed-use corridor, industrial zone, etc.

Transit agencies in this region: SEPTA operates bus, subway (Broad Street/Market-Frankford Lines), trolley, and Regional Rail in Pennsylvania and some NJ suburbs. PATCO (Delaware River Port Authority) is a separate agency operating the PATCO Speedline between Lindenwold NJ and Center City Philadelphia (16th/Locust). NJ Transit operates bus and commuter rail in New Jersey. These are distinct agencies — do not conflate them."""


class QueryRequest(BaseModel):
    polygon: dict
    question: str = "Describe this area."
    resolution: Optional[int] = None


class QueryResponse(BaseModel):
    answer: str
    cells: list[str]
    resolution: int
    cell_count: int


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    res = req.resolution or pick_resolution(req.polygon)
    cell_ids = polygon_to_cells(req.polygon, res)

    if not cell_ids:
        raise HTTPException(400, "Polygon too small — no H3 cells found.")

    cells = fetch_cells(cell_ids)

    # Fallback: if no DB rows found, try coarser resolution
    if not cells and res > 5:
        fallback_res = 7 if res == 9 else 5
        fallback_ids = polygon_to_cells(req.polygon, fallback_res)
        fallback_cells = fetch_cells(fallback_ids)
        if fallback_cells:
            cell_ids = fallback_ids
            cells = fallback_cells
            res = fallback_res

    if not cells:
        raise HTTPException(404, "No data found for this area. Make sure your polygon is within the bounding box.")

    context = format_cells_for_llm(cells)

    resp = claude.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"{context}\n\nQuestion: {req.question}"
        }],
    )
    answer = resp.content[0].text.strip()

    return QueryResponse(
        answer=answer,
        cells=cell_ids,
        resolution=res,
        cell_count=len(cells),
    )


@app.get("/cells")
def get_cells(ids: str):
    cell_ids = [c.strip() for c in ids.split(",") if c.strip()]
    return fetch_cells(cell_ids)


# Serve frontend
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
