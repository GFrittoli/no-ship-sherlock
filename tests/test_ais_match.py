import pandas as pd
import pytest

from no_ship_sherlock.ais_match import positions_at

T = pd.Timestamp("2026-11-20 05:23:50", tz="UTC")


def _row(mmsi, sec, lat, lon):
    return {"mmsi": mmsi, "timestamp": T + pd.Timedelta(seconds=sec), "lat": lat,
            "lon": lon, "ship_type": "Cargo", "length": 100.0, "sog": 10.0}


def test_interpolates_halfway():
    ais = pd.DataFrame([_row(1, -10, 55.0, 12.0), _row(1, 10, 55.2, 12.4)])
    out = positions_at(ais, T)
    assert out.loc[0, "lat"] == pytest.approx(55.1)
    assert out.loc[0, "lon"] == pytest.approx(12.2)
    assert out.loc[0, "gap_s"] == pytest.approx(10)


def test_skips_ship_without_report_after_image():
    ais = pd.DataFrame([_row(1, -10, 55.0, 12.0), _row(1, -5, 55.0, 12.0)])
    assert positions_at(ais, T).empty


def test_skips_reports_outside_max_gap():
    ais = pd.DataFrame([_row(1, -600, 55.0, 12.0), _row(1, 600, 55.2, 12.4)])
    assert positions_at(ais, T).empty
