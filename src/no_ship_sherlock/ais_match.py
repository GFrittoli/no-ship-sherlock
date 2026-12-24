"""Estimate where each AIS ship was at the moment a radar image was taken.

AIS messages arrive every few seconds to minutes per ship, never exactly at the
image time. For each ship we take its last position before and first position
after the image time and **linearly interpolate** between them. Ships without
a report on both sides within ``max_gap`` are skipped: we don't guess.
"""

from __future__ import annotations

import pandas as pd


def positions_at(ais: pd.DataFrame, when: pd.Timestamp,
                 max_gap: pd.Timedelta = pd.Timedelta(minutes=5)) -> pd.DataFrame:
    """Interpolated position of every ship at time ``when``.

    Args:
        ais: Rows with mmsi, timestamp (UTC), lat, lon, ship_type, length, sog.
        when: Image acquisition time (UTC).
        max_gap: Ignore ships whose nearest reports on either side are further
            than this from ``when``.

    Returns:
        One row per ship: mmsi, lat, lon, ship_type, length, sog, gap_s
        (seconds to the nearest real report, a measure of position quality).
    """
    near = ais[(ais["timestamp"] >= when - max_gap) & (ais["timestamp"] <= when + max_gap)]
    rows = []
    for mmsi, g in near.sort_values("timestamp").groupby("mmsi"):
        before = g[g["timestamp"] <= when]
        after = g[g["timestamp"] >= when]
        if before.empty or after.empty:
            continue
        a, b = before.iloc[-1], after.iloc[0]
        span = (b["timestamp"] - a["timestamp"]).total_seconds()
        f = 0.0 if span == 0 else (when - a["timestamp"]).total_seconds() / span
        rows.append({
            "mmsi": mmsi,
            "lat": a["lat"] + f * (b["lat"] - a["lat"]),
            "lon": a["lon"] + f * (b["lon"] - a["lon"]),
            "ship_type": g["ship_type"].iloc[-1],
            "length": g["length"].max(),
            "sog": a["sog"],
            "gap_s": min((when - a["timestamp"]).total_seconds(),
                         (b["timestamp"] - when).total_seconds()),
        })
    return pd.DataFrame(rows)
