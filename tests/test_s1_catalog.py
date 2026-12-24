from datetime import date
from urllib.parse import parse_qs, urlparse

import pytest

from no_ship_sherlock.s1_catalog import build_query, footprint_wkt, parse_products

AOI = {"lat_min": 55.0, "lat_max": 56.0, "lon_min": 12.0, "lon_max": 13.0}


def _product(footprint_poly: str, start: str = "2026-11-20T05:23:38.000Z"):
    return {
        "Name": "S1C_IW_GRDH_1SDV_20261120T052338_X.SAFE",
        "Id": "abc",
        "ContentDate": {"Start": start},
        "ContentLength": 1_790_000_000,
        "Footprint": f"geography'SRID=4326;{footprint_poly}'",
        "Online": True,
    }


def test_footprint_wkt_strips_wrapper():
    assert footprint_wkt("geography'SRID=4326;POINT (1 2)'") == "POINT (1 2)"


def test_build_query_contains_filters():
    url = build_query(AOI, date(2026, 10, 1), date(2026, 11, 1))
    flt = parse_qs(urlparse(url).query)["$filter"][0]
    assert "SENTINEL-1" in flt and "IW_GRDH_1S" in flt
    assert "2026-10-01T00:00:00.000Z" in flt and "2026-11-01T00:00:00.000Z" in flt


def test_parse_products_coverage_and_pass():
    full = "POLYGON ((11 54, 14 54, 14 57, 11 57, 11 54))"          # covers whole AOI
    half = "POLYGON ((11 54, 12.5 54, 12.5 57, 11 57, 11 54))"      # west half only
    df = parse_products(
        [_product(full), _product(half, start="2026-11-20T16:44:00.000Z")], AOI
    )
    assert df["aoi_coverage"].tolist() == [pytest.approx(1.0), pytest.approx(0.5)]
    assert df["pass"].tolist() == ["descending", "ascending"]
    assert df["size_gb"].iloc[0] == pytest.approx(1.79)
    assert df["satellite"].iloc[0] == "S1C"


def test_fetch_all_paginates(monkeypatch):
    import io
    import json

    from no_ship_sherlock import s1_catalog

    pages = [
        {"value": [{"n": 1}, {"n": 2}], "@odata.nextLink": "http://x/page2"},
        {"value": [{"n": 3}, {"n": 4}]},          # full page, no nextLink -> try $skip
        {"value": [{"n": 5}]},                    # short page -> stop
    ]
    urls = []

    def fake_urlopen(url, timeout):
        urls.append(url)
        return io.BytesIO(json.dumps(pages[len(urls) - 1]).encode())

    monkeypatch.setattr(s1_catalog.urllib.request, "urlopen", fake_urlopen)
    out = s1_catalog.fetch_all("http://x/q?%24top=2", page_size=2)
    assert [p["n"] for p in out] == [1, 2, 3, 4, 5]
    assert urls[1] == "http://x/page2" and "%24skip=4" in urls[2]
