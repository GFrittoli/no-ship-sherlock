import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from no_ship_sherlock.dma_ais import candidate_urls, filter_day, load_config, zip_name

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT_ROOT / "configs" / "dma_ais.toml"

HEADER = (
    "# Timestamp,Type of mobile,MMSI,Latitude,Longitude,Navigational status,ROT,SOG,"
    "COG,Heading,IMO,Callsign,Name,Ship type,Cargo type,Width,Length,"
    "Type of position fixing device,Draught,Destination,ETA,Data source type,A,B,C,D"
)
ROWS = [
    # inside AOI, Class A cargo ship -> kept
    "22/11/2026 10:15:00,Class A,219000001,55.70,12.70,Under way using engine,0,12.5,"
    "180.0,181,IMO1,OXAB,TESTSHIP,Cargo,,20,150,GPS,7.5,AARHUS,,AIS,,,,",
    # inside AOI, Class B pleasure craft -> kept
    "22/11/2026 10:16:00,Class B,219000002,55.80,12.60,Unknown value,,5.0,90.0,,"
    "Unknown,Unknown,SAILOR,Pleasure,,3,10,GPS,,Unknown,,AIS,,,,",
    # base station inside AOI -> dropped
    "22/11/2026 10:17:00,Base Station,2190064,55.75,12.65,Unknown value,,,,,"
    "Unknown,Unknown,,Undefined,,,,GPS,,Unknown,,AIS,,,,",
    # ship outside AOI (North Sea) -> dropped
    "22/11/2026 10:18:00,Class A,219000003,56.70,8.00,Moored,0,0,0,0,"
    "Unknown,Unknown,FAR,Tanker,,30,200,GPS,10,,,AIS,,,,",
]


def test_load_config():
    cfg = load_config(CONFIG)
    assert cfg["aoi"]["lat_min"] < cfg["aoi"]["lat_max"]
    assert cfg["source"]["base_url"].startswith("http")


def test_zip_name_and_urls():
    d = date(2025, 6, 1)
    assert zip_name(d) == "aisdk-2025-06-01.zip"
    assert candidate_urls("http://x/", d) == [
        "http://x/aisdk-2025-06-01.zip",
        "http://x/2025/aisdk-2025-06-01.zip",
    ]


def test_filter_day_keeps_only_ships_in_aoi(tmp_path):
    zpath = tmp_path / "aisdk-2026-11-22.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("aisdk-2026-11-22.csv", "\n".join([HEADER, *ROWS]) + "\n")
    aoi = load_config(CONFIG)["aoi"]

    out = filter_day(zpath, aoi, tmp_path / "out")

    assert out.name == "aisdk-2026-11-22.parquet"
    df = pd.read_parquet(out)
    assert sorted(df["mmsi"]) == [219000001, 219000002]
    ship = df.set_index("mmsi").loc[219000001]
    assert ship["ship_type"] == "Cargo"
    assert ship["length"] == pytest.approx(150)
    assert ship["sog"] == pytest.approx(12.5)
    assert ship["timestamp"] == pd.Timestamp("2026-11-22 10:15:00", tz="UTC")


def test_filter_day_drops_bad_mmsi_instead_of_crashing(tmp_path):
    bad_row = ROWS[0].replace("219000001", "NOT_A_NUMBER")
    zpath = tmp_path / "aisdk-2026-11-22.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("aisdk-2026-11-22.csv", "\n".join([HEADER, bad_row, *ROWS]) + "\n")
    df = pd.read_parquet(filter_day(zpath, load_config(CONFIG)["aoi"], tmp_path / "out"))
    assert sorted(df["mmsi"]) == [219000001, 219000002]


def test_download_day_resumes_after_dropped_connection(tmp_path, monkeypatch):
    import io
    import urllib.request
    from datetime import date

    from no_ship_sherlock import dma_ais

    payload = bytes(range(256)) * 40  # 10,240 bytes
    calls = []

    class FakeResp(io.BytesIO):
        def __init__(self, data, headers):
            super().__init__(data)
            self.headers = headers

    def fake_urlopen(req, timeout):
        calls.append(req.get_method())
        if req.get_method() == "HEAD":
            return FakeResp(b"", {"Content-Length": str(len(payload))})
        start = int(req.headers["Range"].split("=")[1].rstrip("-"))
        # First GET drops the connection after 4,000 bytes; the second finishes.
        end = 4000 if start == 0 else len(payload)
        return FakeResp(payload[start:end], {})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out = dma_ais.download_day("http://x", date(2026, 1, 1), tmp_path)
    assert out.read_bytes() == payload
    assert calls == ["HEAD", "GET", "GET"]
