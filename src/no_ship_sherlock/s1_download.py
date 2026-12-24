"""Download Sentinel-1 scenes from the Copernicus Data Space Ecosystem (CDSE).

Downloading needs a free CDSE account. The username and password are read from
``.env`` (``CDSE_USERNAME`` / ``CDSE_PASSWORD``), never from code or config.

How it works:

1. :func:`get_token` exchanges username + password for a short-lived *access
   token* (OAuth2 "password grant"). The token, not the password, is what we
   send with the download request.
2. :func:`download_product` streams ``Products(<id>)/$value`` (a zip of the
   ``.SAFE`` folder) to disk, writing a ``.part`` file first and renaming it
   when complete, like the AIS downloader.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.parse
import urllib.request
from pathlib import Path

log = logging.getLogger("no_ship_sherlock.s1_download")

TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
    "protocol/openid-connect/token"
)
DOWNLOAD_URL = "https://download.dataspace.copernicus.eu/odata/v1/Products({id})/$value"
BLOCK = 1 << 20  # 1 MiB


class MissingCredentialsError(RuntimeError):
    """Raised when CDSE_USERNAME / CDSE_PASSWORD are not set."""


def credentials_from_env() -> tuple[str, str]:
    """Read CDSE credentials from the environment (loaded from .env)."""
    user = os.environ.get("CDSE_USERNAME", "").strip()
    password = os.environ.get("CDSE_PASSWORD", "").strip()
    if not user or not password:
        raise MissingCredentialsError(
            "Set CDSE_USERNAME and CDSE_PASSWORD in .env (see .env.example)"
        )
    return user, password


def token_request(username: str, password: str) -> urllib.request.Request:
    """Build the POST request that asks CDSE for an access token."""
    body = urllib.parse.urlencode(
        {
            "grant_type": "password",
            "client_id": "cdse-public",
            "username": username,
            "password": password,
        }
    ).encode()
    return urllib.request.Request(TOKEN_URL, data=body, method="POST")


def get_token(username: str, password: str) -> str:
    """Return a CDSE access token (valid ~10 minutes)."""
    with urllib.request.urlopen(token_request(username, password), timeout=60) as r:
        return json.load(r)["access_token"]


def download_product(product_id: str, name: str, token: str, out_dir: str | Path) -> Path:
    """Download one product as ``<out_dir>/<name>.zip`` unless already present.

    Args:
        product_id: The catalogue ``Id`` (a UUID) of the product.
        name: Product name, e.g. ``S1C_IW_GRDH_1SDV_..._A7AB.SAFE``.
        token: Access token from :func:`get_token`.
        out_dir: Destination folder.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / (name.removesuffix(".SAFE") + ".SAFE.zip")
    if dest.exists():
        log.info("Already downloaded: %s", dest)
        return dest
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(
        DOWNLOAD_URL.format(id=product_id),
        headers={"Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        log.info("Downloading %s (%.2f GB)", name, total / 1e9)
        done, next_report = 0, 0.0
        with open(part, "wb") as fh:
            while block := resp.read(BLOCK):
                fh.write(block)
                done += len(block)
                if total and done / total >= next_report:
                    log.info("  %3.0f%%", 100 * done / total)
                    next_report += 0.1
    if total and done != total:
        raise IOError(f"incomplete download: {done} of {total} bytes (kept {part})")
    part.rename(dest)
    return dest
