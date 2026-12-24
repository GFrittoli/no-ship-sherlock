"""Download and filter Danish Maritime Authority (DMA) historical AIS data.

The DMA publishes one zip per day containing a single CSV with every AIS
message received in Danish waters (~570 MB zipped, several GB unzipped).
Each row already carries the ship's static info (type, length, width), which
makes it a convenient source of labels for ships seen in Sentinel-1 images.

Pipeline for one day:

1. :func:`download_day` fetches ``aisdk-YYYY-MM-DD.zip`` into ``raw_dir``.
2. :func:`filter_day` streams the CSV out of the zip in chunks (never
   unzipping the whole thing to disk), keeps only ship messages inside the
   area of interest, and writes a compact Parquet file to ``processed_dir``.
"""

from __future__ import annotations

import logging
import tomllib
import urllib.error
import urllib.request
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger("no_ship_sherlock.dma_ais")

CHUNK_ROWS = 1_000_000
DOWNLOAD_BLOCK = 1 << 20  # 1 MiB

# Original CSV column -> our snake_case name. Columns not listed are dropped.
COLUMNS = {
    "# Timestamp": "timestamp",
    "Type of mobile": "mobile_type",
    "MMSI": "mmsi",
    "Latitude": "lat",
    "Longitude": "lon",
    "Navigational status": "nav_status",
    "SOG": "sog",
    "COG": "cog",
    "Heading": "heading",
    "IMO": "imo",
    "Name": "name",
    "Ship type": "ship_type",
    "Width": "width",
    "Length": "length",
    "Draught": "draught",
}
# Only real ships: drop base stations, AtoN buoys, SAR aircraft, etc.
SHIP_MOBILE_TYPES = ("Class A", "Class B")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate the DMA AIS TOML config."""
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    for section, keys in {
        "source": ("base_url",),
        "aoi": ("lat_min", "lat_max", "lon_min", "lon_max"),
        "output": ("raw_dir", "processed_dir"),
    }.items():
        if section not in cfg:
            raise KeyError(f"config is missing section [{section}]")
        for key in keys:
            if key not in cfg[section]:
                raise KeyError(f"config is missing {section}.{key}")
    return cfg


def zip_name(day: date) -> str:
    """File name the DMA uses for one day, e.g. ``aisdk-2025-06-01.zip``."""
    return f"aisdk-{day:%Y-%m-%d}.zip"


def candidate_urls(base_url: str, day: date) -> list[str]:
    """URLs to try for a day.

    Recent days sit at the bucket root; older ones were moved into a
    ``YYYY/`` folder, and the cut-off moves over time, so try both.
    """
    base = base_url.rstrip("/")
    name = zip_name(day)
    return [f"{base}/{name}", f"{base}/{day:%Y}/{name}"]


def download_day(base_url: str, day: date, raw_dir: str | Path, attempts: int = 8) -> Path:
    """Download one day's zip unless it is already present.

    Writes to a ``.part`` file first and renames it only when its size matches
    what the server announced, so a cut-off download never looks finished.
    If the server drops the connection early (the DMA server sometimes does),
    the download **resumes** from where it stopped using an HTTP ``Range``
    request, up to ``attempts`` times.

    Returns:
        Path to the downloaded zip.

    Raises:
        FileNotFoundError: If no candidate URL has the file.
        IOError: If the file is still incomplete after all attempts.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / zip_name(day)
    if dest.exists():
        log.info("Already downloaded: %s", dest)
        return dest
    part = dest.with_suffix(".zip.part")
    url, total = _find_url(base_url, day)
    log.info("Downloading %s (%.0f MB)", url, total / 1e6)
    for attempt in range(1, attempts + 1):
        done = part.stat().st_size if part.exists() else 0
        if done >= total:
            break
        if done:
            log.info("  resuming at %.0f MB (attempt %d)", done / 1e6, attempt)
        req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if done and getattr(resp, "status", 206) != 206:
                    # Server ignored the Range header and is resending the
                    # whole file: start the .part file over.
                    log.warning("  server cannot resume; restarting from 0")
                    done = 0
                    part.unlink()
                next_report = (done / total // 0.1 + 1) * 0.1
                with open(part, "ab") as fh:
                    while block := resp.read(DOWNLOAD_BLOCK):
                        fh.write(block)
                        done += len(block)
                        if done / total >= next_report:
                            log.info("  %3.0f%%", 100 * done / total)
                            next_report += 0.1
        except (OSError, urllib.error.URLError) as exc:
            log.warning("  connection problem: %s", exc)
    done = part.stat().st_size if part.exists() else 0
    if done != total:
        raise IOError(f"incomplete download of {url}: {done} of {total} bytes (kept {part})")
    part.rename(dest)
    return dest


def _find_url(base_url: str, day: date) -> tuple[str, int]:
    """Return the first candidate URL that exists and its size in bytes."""
    for url in candidate_urls(base_url, day):
        req = urllib.request.Request(url, method="HEAD")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return url, int(resp.headers["Content-Length"])
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                continue
            raise
    raise FileNotFoundError(f"no DMA AIS file found for {day}")


def _clean_chunk(chunk: pd.DataFrame, aoi: dict[str, float]) -> pd.DataFrame:
    """Keep ship messages inside the AOI and give columns proper types."""
    chunk = chunk.rename(columns=COLUMNS)
    mask = (
        chunk["mobile_type"].isin(SHIP_MOBILE_TYPES)
        & chunk["lat"].between(aoi["lat_min"], aoi["lat_max"])
        & chunk["lon"].between(aoi["lon_min"], aoi["lon_max"])
    )
    out = chunk.loc[mask].copy()
    out["timestamp"] = pd.to_datetime(
        out["timestamp"], format="%d/%m/%Y %H:%M:%S", utc=True
    )
    for col in ("sog", "cog", "heading", "width", "length", "draught"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    # One malformed MMSI must not kill a whole day: coerce, drop and report.
    mmsi = pd.to_numeric(out["mmsi"], errors="coerce")
    bad = int(mmsi.isna().sum())
    if bad:
        log.warning("  dropped %d rows with an invalid MMSI", bad)
    out = out.loc[mmsi.notna()].copy()
    out["mmsi"] = mmsi.loc[mmsi.notna()].astype("int64")
    return out


def filter_day(
    zip_path: str | Path, aoi: dict[str, float], processed_dir: str | Path
) -> Path:
    """Stream one day's CSV from its zip, filter to the AOI, save Parquet.

    Returns:
        Path to the written Parquet file (``aisdk-YYYY-MM-DD.parquet``).
    """
    zip_path = Path(zip_path)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    dest = processed_dir / (zip_path.stem + ".parquet")

    kept: list[pd.DataFrame] = []
    n_in = 0
    with zipfile.ZipFile(zip_path) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"expected one CSV in {zip_path}, found {csv_names}")
        with zf.open(csv_names[0]) as fh:
            reader = pd.read_csv(
                fh,
                usecols=list(COLUMNS),
                dtype=str,
                chunksize=CHUNK_ROWS,
            )
            for chunk in reader:
                n_in += len(chunk)
                for col in ("Latitude", "Longitude"):
                    chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
                kept.append(_clean_chunk(chunk, aoi))
                log.info("  read %d rows, kept %d so far", n_in, sum(map(len, kept)))

    df = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(
        columns=list(COLUMNS.values())
    )
    df.to_parquet(dest, index=False)
    log.info(
        "Wrote %s: %d of %d rows (%.1f%%), %d unique ships",
        dest, len(df), n_in, 100 * len(df) / max(n_in, 1), df["mmsi"].nunique(),
    )
    return dest
