"""Search the Copernicus Data Space catalogue for Sentinel-1 scenes.

Searching is public (no account needed); downloading scenes needs a free
Copernicus Data Space account. We search IW GRDH scenes (the standard
"ground range detected, high resolution" product, ~10 m pixels, ~1.8 GB each)
and compute how much of our area of interest (AOI) each scene covers, because
a scene that only clips the edge of the AOI is not worth downloading.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import date
from typing import Any

import pandas as pd
from shapely import wkt
from shapely.geometry import box

ODATA_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"


def aoi_polygon(aoi: dict[str, float]):
    """Shapely box for an AOI dict with lat/lon min/max (lon = x, lat = y)."""
    return box(aoi["lon_min"], aoi["lat_min"], aoi["lon_max"], aoi["lat_max"])


def build_query(
    aoi: dict[str, float], start: date, end: date, product_type: str = "IW_GRDH_1S",
    top: int = 1000,
) -> str:
    """Build the OData search URL for Sentinel-1 scenes intersecting the AOI.

    ``end`` is exclusive.
    """
    poly = aoi_polygon(aoi).wkt
    flt = (
        "Collection/Name eq 'SENTINEL-1'"
        f" and OData.CSC.Intersects(area=geography'SRID=4326;{poly}')"
        f" and ContentDate/Start ge {start:%Y-%m-%d}T00:00:00.000Z"
        f" and ContentDate/Start lt {end:%Y-%m-%d}T00:00:00.000Z"
        " and Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType'"
        f" and att/OData.CSC.StringAttribute/Value eq '{product_type}')"
    )
    params = {"$filter": flt, "$top": str(top), "$orderby": "ContentDate/Start asc"}
    return ODATA_URL + "?" + urllib.parse.urlencode(params)


def footprint_wkt(odata_footprint: str) -> str:
    """Strip the ``geography'SRID=4326;...'`` wrapper from an OData footprint."""
    text = odata_footprint
    if text.startswith("geography'"):
        text = text[len("geography'"):].rstrip("'")
    if text.upper().startswith("SRID="):
        text = text.split(";", 1)[1]
    return text


def parse_products(products: list[dict[str, Any]], aoi: dict[str, float]) -> pd.DataFrame:
    """Turn OData product records into a tidy table with AOI coverage.

    Returns:
        DataFrame with name, id, start time (UTC), satellite, orbit direction
        guess (morning passes are descending, evening ascending over Europe),
        size in GB and ``aoi_coverage`` (0..1, fraction of AOI inside the scene).
    """
    area = aoi_polygon(aoi)
    rows = []
    for p in products:
        fp = wkt.loads(footprint_wkt(p["Footprint"]))
        start = pd.Timestamp(p["ContentDate"]["Start"]).tz_convert("UTC")
        rows.append(
            {
                "name": p["Name"],
                "id": p["Id"],
                "start_utc": start,
                "satellite": p["Name"][:3],
                "pass": "descending" if start.hour < 12 else "ascending",
                "size_gb": round(p["ContentLength"] / 1e9, 2),
                "aoi_coverage": round(fp.intersection(area).area / area.area, 3),
                "online": p.get("Online"),
            }
        )
    return pd.DataFrame(rows)


def search(
    aoi: dict[str, float], start: date, end: date, product_type: str = "IW_GRDH_1S"
) -> pd.DataFrame:
    """Search the catalogue and return the scenes table (see parse_products)."""
    products = fetch_all(build_query(aoi, start, end, product_type))
    return parse_products(products, aoi)


def fetch_all(url: str, page_size: int = 1000) -> list[dict[str, Any]]:
    """Fetch every result page of an OData query, not just the first.

    The catalogue returns at most ``$top`` records per request. We keep asking
    for the next page (following ``@odata.nextLink`` when the server gives
    one, otherwise increasing ``$skip``) until a page comes back short.
    """
    products: list[dict[str, Any]] = []
    while url:
        with urllib.request.urlopen(url, timeout=120) as r:
            data = json.load(r)
        page = data.get("value", [])
        products.extend(page)
        if data.get("@odata.nextLink"):
            url = data["@odata.nextLink"]
        elif len(page) == page_size:
            # $skip is an absolute offset: skip everything fetched so far.
            url = _with_skip(url, len(products))
        else:
            url = ""
    return products


def _with_skip(url: str, skip: int) -> str:
    parts = urllib.parse.urlsplit(url)
    query = dict(urllib.parse.parse_qsl(parts.query))
    query["$skip"] = str(skip)
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))
