# The code, explained line by line

This file walks through every module in `src/straitwatch/` and every script in
`scripts/`, in the order the data flows. Code is quoted in small blocks, and
each block is followed by what it does and why.

The math behind the logic (formulas, statistics, geometry) is in
[`math.md`](math.md). For the big-picture guided tour (what each file is for and why it was built that way), see the [ML_Project code walkthrough](https://claude.ai/artifact/T7v1vXKVtqttJp81w4huX6).

**This file is updated every time code is added or changed.**

---

## 0. Python basics that appear everywhere

| Pattern | Meaning |
|---|---|
| `from __future__ import annotations` | Lets type hints such as `str \| Path` work smoothly. It doesn't change behaviour. |
| `def f(x: int, y: float = 2.0) -> str:` | A function. `x: int` is a *type hint* (documentation, not enforcement). `= 2.0` is a default value. `-> str` is what the function returns. |
| `"""..."""` under a `def` | The *docstring*: the function's own documentation. |
| `log = logging.getLogger("name")` and `log.info(...)` | Prints timestamped progress messages instead of `print`, which can also go to a file. |
| `Path("data") / "raw"` | `pathlib` builds file paths with `/`, which works on every operating system. |
| `with open(...) as fh:` | Opens something and **closes it automatically** at the end of the block, even after an error. |
| `np.` / `pd.` | NumPy (fast arrays of numbers) and pandas (tables called *DataFrames*). |
| `df[mask]` | Keeps the rows of a table where `mask` is `True`. |
| `if __name__ == "__main__": sys.exit(main())` | At the bottom of scripts: run `main()` only when the file is executed, not when it's imported. The exit code (0 = OK) goes back to the shell. |

---

## 1. `src/straitwatch/dma_ais.py`: Danish AIS download and filter

### Imports and constants

```python
import tomllib, urllib.error, urllib.request, zipfile
from datetime import date
import pandas as pd
```
`tomllib` reads TOML config files. `urllib` downloads over HTTP. `zipfile`
reads zip archives. All three are built into Python, so nothing extra to install.

```python
CHUNK_ROWS = 1_000_000
DOWNLOAD_BLOCK = 1 << 20  # 1 MiB
```
- `1_000_000`: underscores make big numbers readable, and Python ignores them.
- `1 << 20` means 2²⁰ = 1,048,576 bytes = 1 MiB (a *bit shift*).

```python
COLUMNS = {"# Timestamp": "timestamp", "Type of mobile": "mobile_type", "MMSI": "mmsi", ...}
SHIP_MOBILE_TYPES = ("Class A", "Class B")
```
A dictionary from original CSV column names to short names. Only these
columns are ever loaded. The tuple lists the AIS transmitter classes we keep
(ships), which leaves out base stations and buoys.

### `load_config(path)`

```python
with open(path, "rb") as fh:
    cfg = tomllib.load(fh)
```
Opens the file in binary mode (`"rb"`, which `tomllib` requires) and parses it into
nested dictionaries, e.g. `cfg["aoi"]["lat_min"]`.

```python
for section, keys in {"source": ("base_url",), "aoi": (...), "output": (...)}.items():
    if section not in cfg:
        raise KeyError(f"config is missing section [{section}]")
    for key in keys:
        if key not in cfg[section]:
            raise KeyError(f"config is missing {section}.{key}")
return cfg
```
Checks that every required setting exists, and stops with a clear message if
one is missing. `f"..."` is an *f-string*: `{section}` gets replaced by the
variable's value.

### `zip_name(day)` and `candidate_urls(base_url, day)`

```python
return f"aisdk-{day:%Y-%m-%d}.zip"
```
`{day:%Y-%m-%d}` formats a date as `2026-11-20`.

```python
base = base_url.rstrip("/")
return [f"{base}/{name}", f"{base}/{day:%Y}/{name}"]
```
`rstrip("/")` removes a trailing slash so we never produce `//`. It returns two
URLs: recent files sit at the top level, older ones in a year folder.

### `download_day(base_url, day, raw_dir, attempts)` and `_find_url`

```python
if dest.exists():
    return dest
part = dest.with_suffix(".zip.part")
url, total = _find_url(base_url, day)
```
If the finished zip already exists, it stops here (*idempotent*: running it twice
does no extra work). Otherwise `_find_url` sends a **HEAD** request (asks
"does this file exist and how big is it?" without downloading it) to each
candidate URL, and returns the first that exists plus its size `total`.

```python
for attempt in range(1, attempts + 1):
    done = part.stat().st_size if part.exists() else 0
    if done >= total:
        break
    req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
```
Up to 8 attempts. `done` = how many bytes we already have on disk.
The **`Range: bytes=N-`** header asks the server for the file *starting at byte N*,
so after a dropped connection we **resume** instead of starting over.

**Why this exists (real bug, 12 Dec):** the Danish server closed the connection
after 88 of 568 MB *without any error*. The old code thought it was finished and
renamed the partial file to `.zip`, and the filter then crashed with
`BadZipFile`. Lesson: **never trust that a download is complete; check its size.**

```python
with urllib.request.urlopen(req, timeout=60) as resp:
    if done and getattr(resp, "status", 206) != 206:
        done = 0
        part.unlink()
```
A server that honours `Range` answers with status **206 Partial Content**.
If it answers 200 instead, it's sending the whole file again, so we delete the
partial file and start over (appending would corrupt it).

```python
    with open(part, "ab") as fh:
        while block := resp.read(DOWNLOAD_BLOCK):
            fh.write(block)
            done += len(block)
```
`"ab"` = **a**ppend in **b**inary mode: new bytes go after the existing ones.
`:=` (the "walrus" operator) reads 1 MiB *and* checks that it isn't empty in one step.

```python
except (OSError, urllib.error.URLError) as exc:
    log.warning("  connection problem: %s", exc)
...
if done != total:
    raise IOError(...)
part.rename(dest)
```
A network error just triggers the next attempt. At the end, the file is only
renamed to `.zip` if its size is **exactly** what the server announced.

### `scripts/fetch_dma_ais.py`: skipping finished days
```python
if (processed_dir / f"aisdk-{day:%Y-%m-%d}.parquet").exists():
    continue
```
If that day's Parquet already exists, it skips the day, even when the zip was deleted
with `--delete-zip`, so re-running a batch never downloads the same day twice.

### `_clean_chunk(chunk, aoi)`

```python
chunk = chunk.rename(columns=COLUMNS)
mask = (
    chunk["mobile_type"].isin(SHIP_MOBILE_TYPES)
    & chunk["lat"].between(aoi["lat_min"], aoi["lat_max"])
    & chunk["lon"].between(aoi["lon_min"], aoi["lon_max"])
)
out = chunk.loc[mask].copy()
```
- `isin`: True where the value is in the list.
- `between(a, b)`: True where a ≤ value ≤ b. Missing values (NaN) give False.
- `&` combines conditions element by element (both must hold). Each condition is in brackets.
- `.loc[mask]` keeps the True rows. `.copy()` makes an independent table, so later edits don't touch the original.

```python
out["timestamp"] = pd.to_datetime(out["timestamp"], format="%d/%m/%Y %H:%M:%S", utc=True)
for col in ("sog", "cog", "heading", "width", "length", "draught"):
    out[col] = pd.to_numeric(out[col], errors="coerce")
```
Converts the text `20/11/2026 05:23:41` into a real UTC time. `format` tells
pandas the exact pattern (day first!). `to_numeric(..., errors="coerce")` turns
text into numbers, and anything unreadable becomes NaN instead of crashing.

```python
mmsi = pd.to_numeric(out["mmsi"], errors="coerce")
bad = int(mmsi.isna().sum())
if bad:
    log.warning("  dropped %d rows with an invalid MMSI", bad)
out = out.loc[mmsi.notna()].copy()
out["mmsi"] = mmsi.loc[mmsi.notna()].astype("int64")
```
Same idea for the ship ID: bad IDs are counted, reported and dropped, then the
column becomes a 64-bit integer.

### `filter_day(zip_path, aoi, processed_dir)`

```python
with zipfile.ZipFile(zip_path) as zf:
    csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
```
A *list comprehension*: "every name in the zip that ends with .csv". We expect
exactly one.

```python
    with zf.open(csv_names[0]) as fh:
        reader = pd.read_csv(fh, usecols=list(COLUMNS), dtype=str, chunksize=CHUNK_ROWS)
        for chunk in reader:
            n_in += len(chunk)
            for col in ("Latitude", "Longitude"):
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
            kept.append(_clean_chunk(chunk, aoi))
```
- `zf.open` decompresses **as it reads**, so the 2.7 GB CSV never lands on disk.
- `chunksize` turns `read_csv` into a loop that hands over 1 million rows at a time, which keeps memory flat.
- `dtype=str` reads everything as text first (safe), then we convert the columns we need.
- Each cleaned chunk (about 5% of the rows) is added to the `kept` list.

```python
df = pd.concat(kept, ignore_index=True)
df.to_parquet(dest, index=False)
```
Glues the pieces into one table, numbers the rows 0..N again, and saves it as
Parquet. **Why Parquet and not CSV?** It is a compressed, typed, column-by-column format: the
22 Nov day went from a 2.7 GB CSV to a 15 MB Parquet that loads in a fraction of a second and
remembers that `timestamp` is a time and `length` a number.

### `scripts/fetch_dma_ais.py`

```python
parser.add_argument("start", type=date.fromisoformat)
parser.add_argument("--end", type=date.fromisoformat)
parser.add_argument("--delete-zip", action="store_true")
```
`argparse` reads the command line. `type=date.fromisoformat` turns
`"2026-11-20"` into a date. `action="store_true"` makes `--delete-zip` an
on/off switch.

```python
day, end = args.start, args.end or args.start
while day <= end:
    zip_path = download_day(...)
    filter_day(zip_path, cfg["aoi"], processed_dir)
    if args.delete_zip:
        zip_path.unlink()
    day += timedelta(days=1)
```
`args.end or args.start`: if no `--end` was given, do one day. The loop runs
day by day. `unlink()` deletes a file.

---

## 2. `src/straitwatch/s1_catalog.py`: which satellite images exist?

```python
def aoi_polygon(aoi):
    return box(aoi["lon_min"], aoi["lat_min"], aoi["lon_max"], aoi["lat_max"])
```
`shapely.geometry.box` makes a rectangle polygon. Note the order: **x = longitude, y = latitude**.

```python
flt = (
    "Collection/Name eq 'SENTINEL-1'"
    f" and OData.CSC.Intersects(area=geography'SRID=4326;{poly}')"
    f" and ContentDate/Start ge {start:%Y-%m-%d}T00:00:00.000Z"
    ...
)
params = {"$filter": flt, "$top": str(top), "$orderby": "ContentDate/Start asc"}
return ODATA_URL + "?" + urllib.parse.urlencode(params)
```
Builds a search in the catalogue's query language (OData): "Sentinel-1 *and*
footprint intersects our rectangle *and* within these dates *and* product type
IW_GRDH_1S". `SRID=4326` means plain latitude/longitude. `urlencode` escapes
spaces and quotes so the text can travel inside a URL.

```python
def footprint_wkt(odata_footprint):
    if text.startswith("geography'"):
        text = text[len("geography'"):].rstrip("'")
    if text.upper().startswith("SRID="):
        text = text.split(";", 1)[1]
```
The catalogue wraps each image outline as `geography'SRID=4326;POLYGON((...))'`.
This peels off the wrapper and keeps the plain `POLYGON((...))` text (WKT, *well-known text*).

```python
fp = wkt.loads(footprint_wkt(p["Footprint"]))
...
"pass": "descending" if start.hour < 12 else "ascending",
"aoi_coverage": round(fp.intersection(area).area / area.area, 3),
```
- `wkt.loads` turns the text into a shapely polygon.
- The pass direction is a shortcut: over Europe, morning passes fly north→south (descending) and evening passes south→north (ascending).
- **Coverage** = area of (image ∩ our box) ÷ area of our box. 1.0 means the whole box is in the image.

```python
def fetch_all(url, page_size=1000):
    products = []
    while url:
        with urllib.request.urlopen(url, timeout=120) as r:
            data = json.load(r)
        page = data.get("value", [])
        products.extend(page)
        if data.get("@odata.nextLink"):
            url = data["@odata.nextLink"]
        elif len(page) == page_size:
            url = _with_skip(url, len(products))
        else:
            url = ""
    return products
```
**Pagination**: the server sends at most 1,000 results per answer. Keep asking
until an answer is short. If the server gives a "next page" link we follow it,
otherwise we add `$skip=<already received>`. `url = ""` is false, so it ends
the `while`.

### `scripts/search_s1.py`
It loads the AOI, calls `search`, keeps rows with `aoi_coverage >= --min-coverage`,
saves `data/processed/s1_catalog.csv` and prints the table plus the total GB.

---

## 3. `src/straitwatch/s1_download.py`: download an image

```python
def credentials_from_env():
    user = os.environ.get("CDSE_USERNAME", "").strip()
    ...
    if not user or not password:
        raise MissingCredentialsError(...)
```
Reads the login from environment variables (filled from `.env` by
`load_dotenv`). `.strip()` removes accidental spaces. With no login, the program
stops with a clear message.

```python
body = urllib.parse.urlencode({"grant_type": "password", "client_id": "cdse-public",
                               "username": username, "password": password}).encode()
return urllib.request.Request(TOKEN_URL, data=body, method="POST")
```
Builds an **OAuth2 token request**: we POST our login once and get back an
*access token*, a long random string valid for about 10 minutes. `.encode()` turns text into bytes.

```python
with urllib.request.urlopen(token_request(username, password), timeout=60) as r:
    return json.load(r)["access_token"]
```
Sends it and pulls `access_token` out of the JSON answer.

```python
req = urllib.request.Request(DOWNLOAD_URL.format(id=product_id),
                             headers={"Authorization": f"Bearer {token}"})
```
Every download request carries the header `Authorization: Bearer <token>`.
That proves we're logged in without sending the password again.

The rest copies the `.part` pattern from the AIS downloader. There's one extra safety check:
```python
if total and done != total:
    raise IOError(f"incomplete download: ...")
```
If the connection dropped early, we refuse to rename the file.

### `scripts/download_s1.py`
```python
picked = cat[cat["start_utc"].str[:10].isin(args.dates)]
for row in picked.itertuples():
    token = get_token(user, password)
    download_product(row.id, row.name, token, args.out_dir)
```
`.str[:10]` takes the first 10 characters of the time text (`2026-11-20`) to
match the requested dates. It gets a **fresh token for each image**, because a
download can outlast a token's 10 minutes.

---

## 4. `src/straitwatch/s1_crop.py`: cut out and map-project the image

```python
UTM33N = CRS.from_epsg(32633)
```
A *coordinate reference system*: UTM zone 33 North measures positions in
**metres** (easting, northing) instead of degrees. That's ideal for 10 m pixels
and distances. EPSG:32633 is its official code.

### `measurement_path(safe_zip, pol)`
```python
hits = [n for n in zf.namelist()
        if "/measurement/" in n and f"-{pol.lower()}-" in n and n.endswith(".tiff")]
return f"/vsizip/{Path(safe_zip).resolve()}/{hits[0]}"
```
The product zip contains a `measurement/` folder with one TIFF per polarisation
(VV and VH). We pick VV. `/vsizip/` is a GDAL trick that lets rasterio read
a file **inside** a zip without unzipping it.

### `aoi_window(gcps, aoi, shape, pad)`
```python
t = GCPTransformer(gcps)
rows, cols = t.rowcol(lons, lats)
```
The raw image has ground control points (pixel ↔ lon/lat). The transformer fits
a smooth function through them, so we can ask "which pixel is at this
lon/lat?". We do that for the 4 corners of our box.

```python
r0 = max(min(rows) - pad, 0)
r1 = min(max(rows) + pad, shape[0])
...
return Window(c0, r0, c1 - c0, r1 - r0)
```
Takes the smallest rectangle of pixels around those 4 points, adds a 200-pixel
margin, and clips to the image edges. `Window(col, row, width, height)`.

### `utm_grid(aoi, res)`
```python
tr = Transformer.from_crs("EPSG:4326", UTM33N, always_xy=True)
xs, ys = tr.transform([lon corners], [lat corners])
x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
width, height = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
return from_origin(x0, y1, res, res), width, height
```
Converts the box corners to UTM metres, then defines an output grid of 10 m
squares covering them. `from_origin(left, top, 10, 10)` builds the *affine
transform*: the rule "pixel (row, col) → map (x, y)". `np.ceil` rounds up so
the grid fully covers the box.

### `crop_to_aoi(...)`
```python
with rasterio.open(measurement_path(safe_zip, pol)) as src:
    gcps, gcp_crs = src.gcps
    win = aoi_window(gcps, aoi, (src.height, src.width))
    data = src.read(1, window=win).astype("float32")
```
Opens the VV band, reads its GCPs, and reads **only our window** (band 1) as
32-bit floats.

```python
shifted = [GroundControlPoint(row=g.row - win.row_off, col=g.col - win.col_off,
                              x=g.x, y=g.y, z=g.z) for g in gcps]
```
The GCPs refer to the full image. Our array starts at `(row_off, col_off)`, so
we subtract that from every GCP. Otherwise they'd point to the wrong pixels.

```python
dst = np.full((height, width), np.nan, dtype="float32")
data[data == 0] = np.nan
reproject(source=data, destination=dst, gcps=shifted, src_crs=gcp_crs,
          dst_transform=transform, dst_crs=UTM33N, resampling=Resampling.bilinear, ...)
```
Makes an empty output grid (NaN = no data) and marks 0-valued pixels as no
data. `reproject` fills each output pixel by finding where it falls in the
radar image (through the GCPs) and blending the 4 nearest pixels (*bilinear*).

```python
with np.errstate(divide="ignore", invalid="ignore"):
    db = 20 * np.log10(dst)
```
Converts to **decibels** (see math.md). `errstate` silences the warning about
log(NaN).

```python
with rasterio.open(out_path, "w", driver="GTiff", ..., crs=UTM33N, transform=transform,
                   nodata=np.nan, compress="deflate", tiled=True) as out:
    out.write(db, 1)
```
Writes a GeoTIFF: the pixels plus the map information (CRS + transform), so
any GIS program knows where every pixel is. `deflate` compresses losslessly.
`tiled` stores it in blocks, so reading a small window later is fast.

---

## 5. `src/straitwatch/ais_match.py`: where was each ship at image time?

```python
near = ais[(ais["timestamp"] >= when - max_gap) & (ais["timestamp"] <= when + max_gap)]
for mmsi, g in near.sort_values("timestamp").groupby("mmsi"):
```
Keeps reports within ±5 minutes of the image, sorts them by time, and handles
one ship (`mmsi`) at a time. `g` is that ship's mini-table.

```python
before = g[g["timestamp"] <= when]
after = g[g["timestamp"] >= when]
if before.empty or after.empty:
    continue
a, b = before.iloc[-1], after.iloc[0]
```
`a` = the last report before the image, `b` = the first after it. If one side is
missing, we skip the ship (no guessing). `iloc[-1]` is the last row, `iloc[0]` the first.

```python
span = (b["timestamp"] - a["timestamp"]).total_seconds()
f = 0.0 if span == 0 else (when - a["timestamp"]).total_seconds() / span
"lat": a["lat"] + f * (b["lat"] - a["lat"]),
"lon": a["lon"] + f * (b["lon"] - a["lon"]),
```
**Linear interpolation** (math.md §4). `f` is the fraction of the way from `a` to `b`.

```python
"gap_s": min((when - a["timestamp"]).total_seconds(), (b["timestamp"] - when).total_seconds()),
```
How far, in seconds, the nearest real report is. Small = trustworthy position.

### `scripts/overlay_ais.py`
```python
start, stop = re.findall(r"_(\d{8}T\d{6})", name)[:2]
return t0 + (t1 - t0) / 2
```
A *regular expression* finds the two `YYYYMMDDTHHMMSS` times in the product
name (start and stop of the 25-second acquisition). We use the midpoint.

```python
to_utm = Transformer.from_crs("EPSG:4326", UTM33N, always_xy=True)
ships["x"], ships["y"] = to_utm.transform(ships["lon"].values, ships["lat"].values)
```
Puts the AIS positions into the same metres coordinate system as the image.

```python
lo, hi = np.nanpercentile(img, [2, 99.5])
ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=(b.left, b.right, b.bottom, b.top))
```
Contrast stretch: the darkest 2% turn black and the brightest 0.5% turn white.
`extent` lines the picture up with map coordinates, so the AIS points land in the right place.
The extent and the points are divided by 1,000, so the axes read in **km** instead of
6,180,000-style metres.

```python
fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="VV backscatter σ0 (dB); ...")
group = ships["ship_type"].where(ships["ship_type"].isin(TYPE_COLORS), "other types")
for name, g in ships.groupby(group):
```
The **colourbar** says what grey level means (σ0 in dB). `where` keeps a ship type
only if it has its own colour in `TYPE_COLORS` and renames the rest "other types". That way
the legend has one entry per colour, with counts, instead of a dozen yellow entries.
Each figure is described in [`figures.md`](figures.md).

---

## 6. `src/straitwatch/detect.py`: find ships

### `db_to_linear(db)`
```python
return np.power(10.0, db / 10.0)
```
Undoes the dB conversion and gives **intensity** (DN²), which is what the
statistics need. See math.md §2.

### `sea_mask(db, block, threshold_db, coast_buffer, min_water_px)`
```python
valid = np.isfinite(db)
filled = np.where(valid, db, np.nanmedian(db))
```
`valid` = pixels with data. `np.where(cond, a, b)` picks `a` where cond is
True, else `b`, so gaps get filled with the median to keep the filters happy.

```python
smooth = ndimage.median_filter(filled[::5, ::5], size=max(block // 5, 3))
smooth = np.repeat(np.repeat(smooth, 5, axis=0), 5, axis=1)[: db.shape[0], : db.shape[1]]
```
- `filled[::5, ::5]` takes every 5th pixel (a 50 m preview, 25× less work).
- `median_filter(size=10)` replaces each pixel with the median of a 10×10 neighbourhood (500 m), which smooths out speckle and ships.
- `np.repeat` blows it back up to full size, and the slice trims any extra edge.

```python
if threshold_db is None:
    threshold_db = otsu_threshold(smooth[valid])
sea = (smooth < threshold_db) & valid
```
Picks the sea/land threshold automatically (Otsu, math.md §5). Sea = darker than it.

```python
sea = ndimage.binary_opening(sea, iterations=3)
sea = ndimage.binary_closing(sea, iterations=10)
```
*Morphology* (math.md §6). **Opening** erases small specks of "sea" (e.g. dark
fields on land). **Closing** fills small holes in the sea (e.g. where a big ship
raised the average).

```python
labels, n = ndimage.label(sea)
sizes = ndimage.sum(sea, labels, np.arange(1, n + 1))
keep = np.flatnonzero(sizes >= min_water_px) + 1
sea = np.isin(labels, keep)
```
- `label` gives every separate blob of water its own number 1..n.
- `sum` counts the pixels of each blob.
- `flatnonzero` finds which blobs are at least 50 km². We add 1 because label numbers start at 1 while array positions start at 0.
- `isin` keeps only those blobs, which drops lakes.

```python
sea = ndimage.binary_erosion(sea, iterations=coast_buffer)
```
**Erosion** shaves 1 pixel off the sea's edge per iteration. 50 iterations = 500 m away from the coast.

### `otsu_threshold(values, bins)`
```python
hist, edges = np.histogram(values, bins=bins)
centers = (edges[:-1] + edges[1:]) / 2
w0 = np.cumsum(hist); w1 = w0[-1] - w0
m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
between = w0 * w1 * (m0 - m1) ** 2
```
Builds a 256-bar histogram. For **every possible cut** at once (thanks to
`cumsum`, running totals): `w0`, `w1` = how many values fall below/above the cut,
`m0`, `m1` = their averages. `between` is Otsu's score (math.md §5).
`np.maximum(w0, 1)` avoids dividing by zero.

```python
best = np.flatnonzero(between >= between.max() * (1 - 1e-9))
return float(centers[best].mean())
```
If several cuts tie (an empty gap between sea and land), it takes the middle of them.

### `cfar(intensity, sea, guard, background, k)`
```python
x = np.where(sea, intensity, 0.0)
w = sea.astype(float)
```
`x` = intensity on sea, 0 on land. `w` = 1 on sea, 0 on land (a *weight*), so
land never pollutes the sea statistics.

```python
def box_sum(a, size):
    return ndimage.uniform_filter(a, size=size, mode="constant") * size * size
```
`uniform_filter` computes the **average** over a size×size square around each
pixel, very fast. Multiplying by size² turns the average into a **sum**.

```python
n  = box_sum(w, background) - box_sum(w, guard)
s1 = box_sum(x, background) - box_sum(x, guard)
s2 = box_sum(x * x, background) - box_sum(x * x, guard)
```
Big square minus small square = **ring**. For every pixel we get:
`n` = number of sea pixels in the ring, `s1` = sum of their intensities,
`s2` = sum of squared intensities.

```python
mean = s1 / n
var = np.maximum(s2 / n - mean**2, 0.0)
enough = n > 0.25 * (background**2 - guard**2)
return sea & enough & (intensity > mean + k * np.sqrt(var))
```
Mean and variance from the sums (math.md §7). `np.maximum(..., 0)` guards
against tiny negative values from rounding. `enough`: at least 25% of the ring
must be sea. Detection = on sea, with a valid ring, and brighter than
mean + k·std.

### `group_detections(hits, db, transform, min_pixels)`
```python
labels, n = ndimage.label(hits, structure=np.ones((3, 3)))
```
Numbers each group of touching detected pixels. `np.ones((3,3))` means
diagonal neighbours count as touching (*8-connectivity*).

```python
weights = np.where(hits, db_to_linear(np.nan_to_num(db, nan=0.0)), 0.0)
rows_cols = ndimage.center_of_mass(weights, labels, idx)
sizes = ndimage.sum(hits, labels, idx)
peaks = ndimage.maximum(np.nan_to_num(db, nan=-np.inf), labels, idx)
slices = ndimage.find_objects(labels)
```
For each object: the **brightness-weighted centre** (math.md §8), the number
of pixels, the brightest value, and the bounding box (`slices`).

```python
if size < min_pixels:
    continue
x, y = rasterio.transform.xy(transform, r, c)
h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
```
Skips tiny objects. Converts the centre's (row, col) into map metres with the
affine transform. The bounding box height/width gives a rough length in pixels.

### `match_ais(dets, ships, max_dist)`
```python
d = np.hypot(dets["x"].values[:, None] - ships["x"].values[None, :],
             dets["y"].values[:, None] - ships["y"].values[None, :])
```
*Broadcasting*: `[:, None]` makes a column and `[None, :]` a row, so the
subtraction produces a full table, **every detection × every ship**.
`hypot(dx, dy)` = √(dx²+dy²), the straight-line distance in metres.

```python
rows, cols = linear_sum_assignment(np.where(d <= max_dist, d, 1e9))
for r, c in zip(rows, cols):
    if d[r, c] > max_dist:
        continue
```
The **Hungarian algorithm** (math.md §9) finds the one-to-one pairing with the
smallest total distance. Pairs beyond 1 km get a huge cost (1e9) so they're
never preferred, and they're thrown away afterwards.

```python
out.loc[out.index[r], ["mmsi", "ship_type", "length", "sog", "match_dist"]] = [...]
```
Copies the ship's AIS info onto the matched detection row.

### `median_composite(paths, block_rows)` and `scripts/build_sea_mask.py`: one mask for all dates

**Why:** the per-image mask varied from 14% to 42% "sea" depending on the day
(windy sea looks bright like land, wet fields look dark like sea), and some
detections ended up on land. A mask built from **all dates together** is stable.

```python
srcs = [rasterio.open(p) for p in paths]
if any((s.height, s.width) != (height, width) for s in srcs):
    raise ValueError("all images must share the same grid")
```
Opens every cropped image. They must all be on the same 10 m UTM grid, which
`crop_to_aoi` guarantees, because pixel (r, c) has to be the same spot in every image.

```python
for r0 in range(0, height, block_rows):
    win = ((r0, min(r0 + block_rows, height)), (0, width))
    stack = np.stack([s.read(1, window=win) for s in srcs])
    out[win[0][0]:win[0][1]] = np.nanmedian(stack, axis=0)
```
Works in **strips** of 1,000 rows so memory stays small. `np.stack` piles the
same strip from all 11 images into a 3-D array (date × row × col).
`np.nanmedian(..., axis=0)` takes the median **along the date axis** for every
pixel, ignoring NaN (no data).

```python
finally:
    for s in srcs:
        s.close()
```
`finally` runs even if something fails, so files are always closed.

`build_sea_mask.py` runs the usual `sea_mask()` on that median image and saves
`sea_mask.tif` (1 = sea) plus the composite itself.

In `detect_ships.py`:
```python
if shared.exists():
    with rasterio.open(shared) as m:
        sea = (m.read(1) == 1) & np.isfinite(db)
```
If the shared mask exists, it's used, limited to pixels this particular image
actually covers (`isfinite`: not NaN). Otherwise it falls back to the old per-image mask.

### `scripts/detect_ships.py`
It runs the four steps above and logs counts and timings. Then it:
```python
rows, cols = rasterio.transform.rowcol(transform, ships["x"], ships["y"])
ships.loc[inside, "on_open_sea"] = sea[np.array(rows)[inside], np.array(cols)[inside]]
```
looks up each AIS ship's pixel in the sea mask, so we only judge the detector on
ships it could actually see (not ones in port). Then it saves
`data/processed/detections/<scene>.csv` and draws green/red/yellow markers.

```python
if args.matcher == "doppler":
    params = MatchParams.from_toml(PROJECT_ROOT / "configs/doppler_match.toml")
    geom = SceneGeometry(PROJECT_ROOT / f"data/raw/s1/{args.scene}.SAFE.zip")
    ais = pd.read_parquet(ais_dir / f"aisdk-{geom.mid_time:%Y-%m-%d}.parquet", columns=[...])
    near = (ais["timestamp"] - geom.mid_time).abs() <= pd.Timedelta(minutes=6)
    states = ship_states(sea_ships, ais[near], geom)
    matched = match_ais_doppler(dets, states, params)
else:
    matched = match_ais(dets, sea_ships, max_dist=args.max_dist)
```
**Pairing with AIS.** By default (`--matcher doppler`), the Doppler-aware matcher (§19): it reads the
noise model from the config, the geometry from the SAFE zip (only the small annotation file, nothing is
extracted), and the day's AIS reports within 6 minutes of the image (enough for the 5-minute interpolation
rule). It then works out each open-sea ship's state at its own imaging time and pairs.
`--matcher radius` is the old nearest-within-`--max-dist` rule. `:%Y-%m-%d` inside an f-string formats a
timestamp as a date. The saved CSV gets extra columns with the new matcher (`match_resid`, `match_d2`, `pred_shift`).

The picture has axes in km, a colourbar for σ0 (dB), and a legend entry for the blue land
tint. Matplotlib only lists things that were drawn with a `label`, so an invisible
zero-size rectangle (`plt.Rectangle((0, 0), 0, 0, ..., label=...)`) is added just to put
the tint in the legend. See [`figures.md`](figures.md).

---

## 7. `src/straitwatch/static_clutter.py`: things that never move

```python
xy = dets[["x", "y"]].to_numpy()
scenes = dets["scene"].to_numpy()
```
Takes the detections of **all** images together: their map positions (an N×2
array) and the image each came from.

```python
tree = cKDTree(xy)
neighbours = tree.query_ball_point(xy, r=radius)
```
A **k-d tree** is an index that answers "which points are within 60 m of this
one?" quickly, without comparing every pair (math.md §13).
`query_ball_point` returns, for every detection, the list of row numbers of its
neighbours, itself included.

```python
n_scenes = np.array([len(set(scenes[idx])) for idx in neighbours])
return pd.Series(n_scenes >= min_scenes, index=dets.index)
```
For each detection: look up the scenes of its neighbours, and `set(...)` removes
duplicates, so two detections in the *same* image count once. If the spot shows
up in at least 3 different images, it's static (True).

## 8. `scripts/process_scenes.py`: run everything on every image

```python
for safe_zip in sorted((PROJECT_ROOT / "data/raw/s1").glob("*.SAFE.zip")):
    scene = safe_zip.name.removesuffix(".SAFE.zip")
    day = f"{scene[17:21]}-{scene[21:23]}-{scene[23:25]}"
```
Loops over every downloaded image. `glob` finds files matching a pattern. The
date is cut out of the product name by position: characters 17–24 are `YYYYMMDD`.

```python
if not (ais_dir / f"aisdk-{day}.parquet").exists():
    continue
if not (PROJECT_ROOT / f"data/processed/labels/{scene}.csv").exists():
    run("overlay_ais.py", str(safe_zip))
run("detect_ships.py", scene)
```
Skips images whose AIS day isn't ready yet. It crops and computes AIS positions only if
not already done, then runs detection. `run` starts the other script with
`subprocess.run(..., check=True)`, the same as typing it in a terminal, and stops if
it fails.

```python
dets = pd.concat(frames, ignore_index=True)
dets["static"] = flag_static(dets, radius=args.radius, min_scenes=args.min_scenes)
```
```python
def run(script: str, *args: str) -> None:
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / script), *args], check=True)
...
run("detect_ships.py", scene, "--matcher", args.matcher)
```
`*args` collects any number of extra arguments into a tuple, and `*args` inside the list unpacks
them again, so `run` can pass flags along. `--matcher` (default `doppler`) chooses how
`detect_ships.py` pairs detections with AIS (§6 and §19); `--matcher radius` gives the old rule.

Stacks all images' detections into one table and adds the `static` column.
The summary counts: training examples (paired with AIS), static objects, and
moving objects without AIS.

---

## 9. `src/straitwatch/ais_recorder.py` (parked, live feed for the target strait)

**Why it's parked.** This was the first piece of code, built to record live AIS over
the target strait from aisstream.io. It works, but aisstream.io has almost no receivers near the strait, so it
records next to nothing there. That is why training uses the Danish archive (§1) instead. The recorder
is kept because it works for any area with coverage. Run it with `python scripts/record_ais.py`
(Ctrl+C to stop); its settings are in `configs/ais.toml` (§22).

```python
load_dotenv(project_root / ".env")
api_key = os.environ.get("AISSTREAM_API_KEY", "").strip()
if not api_key:
    log.error("AISSTREAM_API_KEY is not set. Copy .env.example to .env ...")
    return EXIT_MISSING_KEY
```
The API key is a **secret**: it is never written in code or config. `python-dotenv` copies the lines
of `.env` into environment variables, and `.env` is in `.gitignore`, so it never reaches git. With no
key, the program stops at once with exit code 2 and says how to fix it.

```python
handlers=[
    logging.StreamHandler(),
    logging.FileHandler(log_dir / "ais_recorder.log", encoding="utf-8"),
],
```
Every log line goes to **two places**: the terminal and `logs/ais_recorder.log`. So a recording left
running overnight can be checked the next morning.

```python
def build_subscription(api_key, cfg):
    aoi = cfg["aoi"]
    return {
        "APIKey": api_key,
        "BoundingBoxes": [
            [[aoi["lat_min"], aoi["lon_min"]], [aoi["lat_max"], aoi["lon_max"]]]
        ],
        "FilterMessageTypes": list(cfg["stream"]["message_types"]),
    }
```
Right after connecting, the server must receive (within 3 seconds) a JSON message with the key, the
area and the message types wanted. aisstream wants each corner as **`[lat, lon]`**, the opposite of
the (x = lon, y = lat) order used everywhere else (§2). It is easy to get backwards, so a test checks it.

The key lines of the connection:

```python
async with websockets.connect(url, open_timeout=15) as ws:
    await asyncio.wait_for(ws.send(json.dumps(subscription)), SUBSCRIBE_DEADLINE_S)
    async for raw in ws:
```
`async`/`await` lets the program wait for network messages without freezing,
while a second task prints status every 60 s. `async for` handles each message
as it arrives.

```python
sleep_s = delay + random.uniform(0, delay / 2)
await asyncio.sleep(sleep_s)
delay = min(delay * 2, BACKOFF_MAX_S)
```
Exponential backoff with jitter: wait 1, 2, 4… s (max 60), plus a random extra.
Doubling avoids hammering a struggling server. The random extra (*jitter*) stops many clients from
reconnecting at the same instant.

```python
def reset_backoff() -> None:
    nonlocal delay
    delay = BACKOFF_START_S
...
await _stream_once(url, subscription, writer, stats, reset_backoff)
```
`_stream_once` calls `reset_backoff` for every message received, so once messages flow again the
wait goes back to 1 s. `nonlocal` lets the small inner function change `delay`, a variable of the
function around it.

```python
if isinstance(obj, dict) and "error" in obj and len(obj) <= 2:
    if _is_invalid_key_error(msg):
        raise InvalidApiKeyError(msg)
...
except InvalidApiKeyError as exc:
    log.error("API key rejected by server (%s). Not retrying.", exc)
    return EXIT_INVALID_KEY
```
A rejected key is the one error that is **not** retried: reconnecting would fail forever. The program
stops with exit code 3, so a script that starts it can tell "bad key" (3) from "no key" (2).

```python
record = {"received_utc": now.isoformat(), **obj}
writer.write(record, now)
```
Every message is saved **untouched**, plus the time it arrived, as one JSON line (JSONL) in a daily
file `data/raw/ais/YYYY-MM-DD.jsonl`. Raw data is never modified: parsing happens later, so a parsing
bug can never destroy data.

```python
class _DailyWriter:
    def write(self, record, now):
        path = daily_path(self.out_dir, now)
        if path != self.path:
            self.close()
            self._fh = open(path, "a", encoding="utf-8")
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()
```
`daily_path` names the file by the **UTC** date, so when the date changes at UTC midnight the writer
closes the old file and opens the next one (*rotation*). `"a"` appends, so a restart on the same day
continues the same file. `flush()` pushes each line to disk at once, so a crash loses at most one message.

---

## 10. Tests (`tests/`)

Each `test_*` function builds tiny fake data and `assert`s the result.
Examples:
- `test_filter_day_keeps_only_ships_in_aoi`: a 4-row fake zip. Only the 2 ships inside the box survive.
- `test_interpolates_halfway`: reports at −10 s and +10 s. The position at 0 s must be exactly halfway.
- `test_cfar_finds_both_ships_and_little_else`: a synthetic 400×400 image with land, speckle and 2 "ships". The detector must find exactly 2 objects.
- `test_match_ais_one_to_one_with_distance_limit`: checks the Hungarian pairing beats the greedy "closest first" choice.
- `test_turbine_seen_in_every_scene_is_static_ship_is_not`: a fake turbine (same spot in 4 images) is flagged, and a ship moving 800 m between images is not.
- `test_cut_chip_centred_and_refuses_edges`: a bright pixel at (50, 50) must land in the middle of the chip. Chips that leave the image or contain empty (NaN) pixels are refused.
- `test_normalise_removes_sea_level`: the same chip made 7 dB brighter (a windier day) must give exactly the same normalised chip.
- `test_shipnet_output_shapes`: 5 fake chips in, 5×4 class scores and 5 lengths out.
- `test_augment_keeps_pixel_values`: rotating or mirroring moves pixels around but never changes them.
- `tests/test_doppler.py` (§16): a satellite flying north with a ship sailing west at 1 m/s and 30° incidence must give v_r = −0.5 m/s and a forward shift of R/V × 0.5; predict → invert gives back the same v_r; a still ship and a ship sailing parallel to the track give zero; the FM-rate form equals −R v_r / V.
- `tests/test_doppler_match.py` (§19): a 15 kn ship whose Doppler shift puts it nearer a moored ship's AIS point. The old matcher pairs it with the moored ship, the new one with the right ship. A still ship isn't shifted. A ship with speed (12 kn) but no course could be shifted up to ±400 m. It gets a gate ±850 m along the track (σ = 230 m) but only ±87 m across it, so a detection 350 m along is accepted and one 350 m across is not. A detection 2 km from everything stays unpaired (and the gate is 13.8). AIS "not available" codes (102.3 kn, 360°) give no velocity. The likelihood fit recovers known lag, biases and sigmas from 400 simulated pairs.
- `tests/test_ais_recorder.py` (§9): config loading, the subscription format and its `[lat, lon]` order, and the daily file name at the UTC-midnight boundary and across time zones.

`monkeypatch` (in `test_fetch_all_paginates`) temporarily swaps the real
internet call for a fake one, so the test runs offline in milliseconds.
`tmp_path` is a pytest *fixture*: a fresh temporary folder for each test, so tests never touch the real `data/`.

Run them all with `conda activate straitwatch` and then `python -m pytest -v tests/`.
**Why tests matter here:** a wrong filter would silently produce bad labels, and bad labels quietly
ruin a model. A 4-row fake file proves the logic in milliseconds without downloading 570 MB.

---

## 11. `scripts/keep_awake.sh`: don't let the laptop sleep during long jobs

```bash
set -euo pipefail
```
Bash "strict mode": stop on any error (`-e`), on unset variables (`-u`), and on
a failure anywhere in a pipe (`pipefail`).

**Layer 1: GNOME (screen and desktop idle).**
```bash
gnome-session-inhibit --inhibit idle --inhibit suspend --app-id ML_Project \
  --reason "project jobs running" --inhibit-only &
GNOME_PID=$!
trap 'kill "$GNOME_PID" 2>/dev/null || true' EXIT
```
The desktop normally blanks and locks the screen after 5 minutes of no
keyboard or mouse use. That *looks* like sleep, even though the computer keeps
working (on 12 Dec the system logs showed **0 real suspends** while downloads
continued). This asks GNOME not to treat the session as idle. `--inhibit-only`
means "just hold the block". `&` runs it in the background, `$!` is its process
id, and `trap ... EXIT` kills it automatically when the script ends, however it
ends.

**Layer 2: the system (real sleep, including closing the lid).**
```bash
systemd-inhibit --what="sleep:idle:handle-lid-switch" --who=ML_Project --mode=block "$@"
```
Asks Linux's power manager to block sleep, idle suspend, and suspend-on-lid-close
**for as long as the wrapped command runs**. `"$@"` is the command you passed.

```bash
PATTERN='scripts/(fetch_dma_ais|download_s1|process_scenes|detect_ships|overlay_ais|train)'
... bash -c "while pgrep -f '$PATTERN' >/dev/null; do sleep 60; done"
```
With no command given, the wrapped command is a small loop: every minute,
`pgrep -f` checks whether any project script is still running. When none is
left, the loop ends and both blocks are released.

Check it's active: `systemd-inhibit --list` and `gnome-session-inhibit -l`
(both show `ML_Project`).

**Bug found while writing this:** at first both tools were chained in one command,
but `gnome-session-inhibit` tried to read the *other* tool's options
(`--what=...`) as its own and refused to start. That's why it now runs separately
in the background.

---

## 12. `src/straitwatch/chips.py`: small images around each ship

```python
CLASSES = ["Cargo", "Tanker", "Passenger", "Other"]

def class_index(ship_type) -> int:
    return CLASSES.index(ship_type) if ship_type in CLASSES else CLASSES.index("Other")
```
AIS has about 15 ship types, but most have only a handful of examples (7 military,
3 pilot boats…). A network can't learn a class from 3 pictures, so everything
except the three big groups goes into **Other** (tugs, dredgers, fishing,
sailing…). `CLASSES.index("Tanker")` gives 1: the network works with numbers, not words.

```python
m = re.search(r"_(\d{4})(\d{2})(\d{2})T\d{6}_", scene)
```
`scene_date` pulls the date out of the product name with a **regular expression**:
`\d{4}` means "4 digits", the brackets capture year, month and day, and `T\d{6}`
matches the time that follows. Result: `2026-10-02`.

```python
keep = dets["mmsi"].notna() & ~dets["static"].astype(bool) & (dets["length"] > 0)
```
`training_rows` keeps a detection only if it is **paired with AIS** (it has an MMSI,
so we know the truth), **not static** (not a turbine), and its AIS length is
known (some transponders send 0). `~` means "not", `&` means "and", element by element.
Two new columns are added: `cls` (0–3) and `date`.

```python
half = size // 2
r0, c0 = int(round(row)) - half, int(round(col)) - half
if r0 < 0 or c0 < 0 or r0 + size > db.shape[0] or c0 + size > db.shape[1]:
    return None
chip = db[r0:r0 + size, c0:c0 + size]
```
`cut_chip`: the detection centre (row, col) is rounded to a whole pixel, and the
top-left corner is 32 pixels up and left of it. `db[r0:r0+64, c0:c0+64]` is a
**slice**: rows r0 to r0+63 and columns c0 to c0+63, a 64×64 window = 640 m × 640 m.
A window that would stick out of the image, or that contains NaN (no data), is skipped.

```python
return ((chip - np.median(chip)) / 10.0).astype(np.float32)
```
`normalise`: most of a chip is sea, so its **median is the sea level**. Subtracting it
makes the sea ≈ 0 on every date (the sea is brighter when it's windy). Dividing by 10
puts the ship at about +1 to +3. Neural networks learn best when inputs are around
−1…+3, not around 48 (math.md §15).

```python
return np.isin(dates, test_dates)
```
`split_by_date`: True for every chip whose date is in the test list. **Whole dates**
are held out, never single chips, because the same ship can appear in two images
of the same week. With a random split, the network could "recognise" a ship it
already saw instead of learning ships in general (math.md §19).

## 13. `scripts/make_chips.py`: build the dataset file

```python
for scene, group in rows.groupby("scene"):
    with rasterio.open(PROJECT_ROOT / f"data/processed/s1/{scene}_vv_db.tif") as src:
        db = src.read(1)
    for i, r in group.iterrows():
        chip = cut_chip(db, r["row"], r["col"], args.size)
```
`groupby("scene")` handles the ships image by image, so each 270 MB image is read
**once** (not once per ship). `iterrows` walks over the ships of that image.
The row and column were saved by `detect_ships.py`, so no coordinate maths is needed here.

```python
np.savez_compressed(out / "chips.npz", X=np.stack(chips), cls=..., length=..., date=..., ...)
```
`np.stack` turns the list of 276 arrays of 64×64 into one array of shape
(276, 64, 64). `savez_compressed` stores several named arrays in one zipped file
(~4 MB). Training then loads it in a fraction of a second, without touching the big images.

The picture `outputs/chips_examples.png` shows 6 chips per class with the AIS length.
`fig.colorbar(im, ax=axes, ...)` draws **one** colourbar for the whole grid (`axes` is the
4×6 array of panels). That works because every chip uses the same scale (`vmin=-0.5, vmax=2.0`),
in normalised units: (σ0 − chip median) / 10 dB, see §12. See [`figures.md`](figures.md).

## 14. `src/straitwatch/model.py`: the neural network

```python
def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d(2),
    )
```
One **block** of the network:
- `Conv2d(c_in, c_out, 3, padding=1)`: `c_out` small 3×3 filters slide over the image. Each one learns to respond to a local pattern (a bright edge, a line at some angle…). `padding=1` adds a 1-pixel border so the size stays 64×64 (math.md §16).
- `BatchNorm2d`: rescales each filter's output to mean 0 and spread 1 over the batch. This makes training faster and steadier.
- `ReLU`: keeps positive values and sets negative ones to 0. This "bend" is what lets the network learn non-linear things.
- `MaxPool2d(2)`: keeps the largest value of each 2×2 square. The image halves (64→32) and the next block "sees" a wider area.

```python
self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64),
                              nn.AdaptiveAvgPool2d(1), nn.Flatten())
```
Three blocks: 64×64×1 → 32×32×16 → 16×16×32 → 8×8×64. Early filters see edges,
later ones see whole ship shapes. `AdaptiveAvgPool2d(1)` averages each of the
64 maps into one number, so a chip becomes **64 numbers that describe it**.
Averaging over position also means it doesn't matter exactly where in the chip the ship sits.

```python
self.dropout = nn.Dropout(0.3)
self.class_head = nn.Linear(64, n_classes)
self.length_head = nn.Linear(64, 1)
```
Two **heads** share the same 64 numbers:
- `class_head`: 4 scores, one per class. The highest score is the answer.
- `length_head`: one number, log(length in metres).

`Dropout(0.3)` randomly zeroes 30% of the 64 numbers during training only, so the network
can't rely on a single number. This fights **overfitting** (learning the training
ships by heart). There are 72,565 weights in total, learned from 211 chips.

```python
k = torch.randint(0, 4, (x.shape[0],))
flip = torch.rand(x.shape[0]) < 0.5
c = torch.rot90(x[i], int(k[i]), dims=(1, 2))
out[i] = torch.flip(c, dims=(2,)) if flip[i] else c
```
`augment` (**data augmentation**): each time a chip is used, it is turned by 0, 90,
180 or 270 degrees and maybe mirrored. That gives 8 versions of every ship. A ship
sailing north is the same ship as one sailing east, and this teaches the network that.

```python
counts = np.bincount(labels, minlength=n_classes)
w = counts.sum() / (n_classes * counts)
```
`class_weights`: Cargo has 134 examples and Passenger 30. Mistakes on rare classes get
a bigger weight in the loss, so the network can't win by always saying "Cargo" (math.md §17).

## 15. `scripts/train.py`: training and testing

> **Updated 2026-12-14:** `train.py` now trains several seeds, takes 1 or 2 image layers and optional
> measured numbers, and writes everything to `outputs/runs/<tag>/`. The training loop below is unchanged;
> the new parts are explained in §26.

```python
d = dict(np.load(".../chips.npz"))
keep = ~np.isin(d["date"], args.drop_dates)
test = split_by_date(d["date"], args.test_dates)
X = torch.tensor(d["X"]).unsqueeze(1)
logL = torch.tensor(np.log(d["length"]))
```
Loads the chips. `--drop-dates` removes dates completely: used while **tuning**, to set aside
the real test dates and score on other "validation" dates instead.
`unsqueeze(1)` adds the channel axis: (N, 64, 64) → (N, 1, 64, 64), because convolution
layers expect "number of channels" (1 for grey radar, 3 for a colour photo).
Lengths are learned as `log(length)` (math.md §18).

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = ShipNet(len(CLASSES)).to(device)
```
Puts the network on the RTX 4050 GPU. `.to(device)` copies the weights into GPU memory.
Each batch is copied there too.

```python
ce = nn.CrossEntropyLoss(weight=class_weights(...))
huber = nn.SmoothL1Loss()
opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
```
- `CrossEntropyLoss`: the class error (math.md §17).
- `SmoothL1Loss`: the length error (Huber loss, math.md §18).
- `Adam`: the optimiser that nudges the weights to lower the loss (math.md §16). `weight_decay` gently pulls weights towards 0, another guard against overfitting.
- The **cosine schedule** shrinks the step size from 3e-4 to 0 over the epochs. In the first run, without it, accuracy jumped between 30% and 73% from one epoch to the next.

```python
for epoch in range(1, args.epochs + 1):
    model.train()
    order = torch.randperm(len(ytr))
    for start in range(0, len(order), args.batch):
        idx = order[start:start + args.batch]
        xb = augment(Xtr[idx]).to(device)
        scores, pred_logL = model(xb)
        loss = ce(scores, ytr[idx]) + args.length_weight * huber(pred_logL, Ltr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    sched.step()
```
**The training loop.** One **epoch** = every training chip seen once.
- `model.train()` switches dropout and batch-norm to training behaviour.
- `randperm` shuffles the order every epoch.
- The chips go in **batches** of 32. For each batch:
  1. augment and send to the GPU;
  2. **forward pass**: the network's guesses;
  3. the loss = class error + length error;
  4. `zero_grad` clears the old gradients, `backward()` computes how each of the 72,565 weights should change to lower the loss (back-propagation), and `opt.step()` changes them.

60 epochs × 7 batches = 420 small steps, taking a few seconds on the GPU.

```python
model.eval()
with torch.no_grad():
    scores, pred_logL = model(X)
pred = scores.argmax(1)
```
`evaluate`: `eval()` turns dropout off and makes batch-norm use its stored averages.
`no_grad()` skips the gradient bookkeeping, since we're only measuring. `argmax(1)` picks
the class with the highest score. Lengths come back with `exp` (undoing the log).

```python
majority = np.bincount(ytr.numpy()).argmax()
base_acc = (yte.numpy() == majority).mean()
base_err = np.median(np.abs(np.median(np.exp(Ltr.numpy())) - true_len))
px_err = np.median(np.abs(d["length_px"][test] * 10.0 - true_len))
balanced = np.mean([(pred[yte == c] == c).mean() for c in ...])
```
**Baselines**: a model only means something if it beats simple rules.
- "Always answer the most common class" (Cargo).
- "Always answer the median training length".
- "Length = longest side of the bright spot × 10 m" (the detector already measures this).

**Balanced accuracy** is the average of the per-class hit rates. It's the fair score when classes have different sizes, and chance level is 25%.
The **confusion matrix** counts, for each true class (row), what the model answered (column).

**The two figures.** `layout="constrained"` lets Matplotlib make room for titles,
labels and colourbars, so they don't overlap (before, the confusion matrix's colourbar sat
on top of the length plot's axis label). Every y-axis now says what it measures and in which unit:
the loss has no unit; accuracy is a fraction from 0 to 1; length error is in metres. The confusion
colourbar counts test chips. The dashed 1:1 line in the length plot has a legend entry.
Both figures are described in [`figures.md`](figures.md).

## 16. `src/straitwatch/doppler.py`: the Doppler shift, forward and backward

Small **pure** functions: numbers in, numbers out, no files. Each works on a
single value or a whole NumPy array at once. The math is in `math.md` §20.

```python
C = 299_792_458.0
KNOT = 1852.0 / 3600.0
```
The speed of light (m/s) and one knot in m/s: a nautical mile (1,852 m) per hour = 0.514 m/s.
The `_` in numbers is just a visual separator.

```python
def _unit(bearing_deg):
    b = np.radians(bearing_deg)
    return np.sin(b), np.cos(b)
```
A **bearing** is measured clockwise from north. Its unit vector in (east, north) is
(sin, cos): 0° → (0, 1) north, 90° → (1, 0) east. The leading `_` means "internal helper".

```python
def azimuth_unit(heading_deg):
    return _unit(heading_deg)

def range_unit(heading_deg, right_looking=True):
    return _unit(np.asarray(heading_deg) + (90.0 if right_looking else -90.0))
```
The two axes of the radar: **azimuth** = the direction the satellite flies; **ground range**
= away from the radar, at a right angle. Sentinel-1 looks right, so that's heading + 90°.
`np.asarray` lets the `+ 90` work on a single number or a whole column.

```python
def ship_velocity(sog_kn, cog_deg):
    speed = np.asarray(sog_kn, dtype=float) * KNOT
    e, n = _unit(cog_deg)
    return speed * e, speed * n
```
AIS speed (knots) and course (degrees) → velocity (east, north) in m/s.

```python
def radial_velocity(v_east, v_north, heading_deg, incidence_deg, right_looking=True):
    re, rn = range_unit(heading_deg, right_looking)
    v_ground_range = np.asarray(v_east) * re + np.asarray(v_north) * rn
    return v_ground_range * np.sin(np.radians(incidence_deg))
```
The **dot product** `v · r̂` keeps only the part of the motion pointing away from the radar.
Multiplying by sin(incidence) tilts it onto the slanted line of sight. Positive = moving away.

```python
def slant_range(two_way_time_s):
    return C * np.asarray(two_way_time_s) / 2.0
```
The annotation stores the pulse's round-trip time. Distance = speed × time / 2 (there and back).

```python
def predicted_azimuth_shift(v_r, slant_range_m, sat_speed):
    return -np.asarray(slant_range_m) * np.asarray(v_r) / np.asarray(sat_speed)

def radial_velocity_from_shift(dx_az, slant_range_m, sat_speed):
    return -np.asarray(dx_az) * np.asarray(sat_speed) / np.asarray(slant_range_m)
```
The rule Δx = −R v_r / V and its **inverse** (solve for v_r). Positive Δx = along the flight direction.

```python
def doppler_shift(v_r, wavelength):
    return -2.0 * np.asarray(v_r) / wavelength

def azimuth_shift_from_fm_rate(v_r, wavelength, fm_rate, ground_speed):
    return np.asarray(ground_speed) * doppler_shift(v_r, wavelength) / np.abs(fm_rate)
```
The same shift computed the "radar engineer's way", from the processor's own numbers:
the extra Doppler f_D, divided by how fast Doppler sweeps (FM rate, Hz/s), gives a delay in seconds;
times the ground speed gives metres. A test checks both ways give the same answer.

```python
def decompose_offset(dx_east, dy_north, heading_deg, right_looking=True):
    ae, an = azimuth_unit(heading_deg)
    re, rn = range_unit(heading_deg, right_looking)
    return dx_east * ae + dy_north * an, dx_east * re + dy_north * rn
```
A **rotation**: turns a map offset (east, north) into (along-track, across-track) parts by
projecting it on the two unit vectors. The length is unchanged.

## 17. `src/straitwatch/s1_geometry.py`: the scene's geometry from the SAFE zip

```python
def load_annotation(safe_zip, pol="vv"):
    with zipfile.ZipFile(safe_zip) as zf:
        hits = [n for n in zf.namelist()
                if "/annotation/s1" in n and f"-{pol.lower()}-" in n and n.endswith(".xml")]
        ...
        return ET.fromstring(zf.read(hits[0]))
```
Opens the 1.7 GB zip **without extracting it**: `namelist()` lists the files inside, and
`zf.read` reads just the small (~2 MB) VV annotation XML. (The `calibration/` and `rfi/` folders
have XMLs too, which is why the path must contain `/annotation/s1`.) `ET.fromstring` parses
the text into a tree we can search.

```python
def orbit_state_vectors(root):
    for o in root.findall("generalAnnotation/orbitList/orbit"):
        rows.append({"time": _time(o.findtext("time")),
                     **{k: float(o.findtext(f"position/{k}")) for k in "xyz"},
                     **{f"v{k}": float(o.findtext(f"velocity/{k}")) for k in "xyz"}})
```
`findall` takes a path of XML tags and returns every match. Each orbit record has a time,
a position and a velocity (x, y, z, Earth-centred, in m and m/s), every 10 s.
`**{...}` unpacks a small dictionary into the row, so the row gets keys x, y, z, vx, vy, vz.

```python
def satellite_speed(root, when):
    t = _seconds(orb["time"], when)
    v = [np.interp(0.0, t, orb[c]) for c in ("vx", "vy", "vz")]
    return float(np.linalg.norm(v))
```
Times are turned into seconds **relative to `when`**, so "the value at `when`" is
`np.interp(0.0, …)`: linear interpolation of each component at time zero. `norm` is the vector
length √(vx²+vy²+vz²): about 7,590 m/s.

```python
def geolocation_grid(root):
    ... "azimuth_time", "slant_range_time", "line", "pixel", "lat", "lon", "incidence"
```
The **tie points**: ~210 spots on a regular grid across the image, each telling when it was
imaged (azimuth time), how far it was (slant-range time) and the incidence angle there.

```python
def azimuth_fm_rate(root, when, slant_range_time):
    best = min(recs, key=lambda r: abs((_time(r.findtext("azimuthTime")) - when).total_seconds()))
    t0 = float(best.findtext("t0"))
    coeffs = [float(c) for c in best.findtext("azimuthFmRatePolynomial").split()]
    dt = np.asarray(slant_range_time) - t0
    return sum(c * dt**i for i, c in enumerate(coeffs))
```
`min(..., key=...)` picks the FM-rate record closest in time. Each record is a polynomial
c₀ + c₁·dt + c₂·dt² in range time. `enumerate` gives (power, coefficient) pairs. Only used as a cross-check.

```python
class SceneGeometry:
    def __init__(self, safe_zip, crs="EPSG:32633", pol="vv"):
        root = load_annotation(safe_zip, pol)
        self.platform_heading = float(root.findtext(info + "platformHeading"))
        self.wavelength = C / float(root.findtext(info + "radarFrequency"))
        self.grid = geolocation_grid(root)
        self.mid_time = self.t_ref + (self.grid["azimuth_time"].max() - self.t_ref) / 2
        self.sat_speed = satellite_speed(root, self.mid_time)
        ...
        x, y = self._to_map.transform(self.grid["lon"].values, self.grid["lat"].values)
        self._interp = LinearNDInterpolator(np.column_stack([x, y]), values)
```
A **class** bundles data with the functions that use it. `__init__` runs once per scene:
it reads everything, projects the tie points to UTM (the same grid as our images), and builds a
`LinearNDInterpolator`. That splits the scattered tie points into triangles and interpolates
linearly inside each one, for three values at once: azimuth time, slant-range time, incidence.
Wavelength = c / frequency = 5.55 cm (C-band).

```python
    def at(self, x, y, step=500.0):
        v = self._interp(x, y)
        gx = (self._interp(x + step, y) - self._interp(x - step, y)) / (2 * step)
        gy = (self._interp(x, y + step) - self._interp(x, y - step)) / (2 * step)
        heading = np.degrees(np.arctan2(gx[:, 0], gy[:, 0]))
        range_bearing = np.degrees(np.arctan2(gx[:, 1], gy[:, 1]))
        ground_speed = 1.0 / np.hypot(gx[:, 0], gy[:, 0])
```
The geometry at any map point. The clever part is the **flight direction**: instead of trusting
`platformHeading` (a true bearing, while our map is UTM), it uses the direction in which
**azimuth time grows fastest**. That's the gradient, estimated with **central differences** 500 m
either side. `arctan2(east, north)` turns it into a bearing in the map's own frame, so the ~2° UTM
rotation is already included. The same trick on slant-range time gives the range direction
(it comes out at heading + 90.1°, confirming the right-looking geometry).
The gradient is in seconds per metre, so its inverse is metres per second: how fast the
zero-Doppler line sweeps the ground (~6,760 m/s).

## 18. `scripts/doppler_check.py`: does the shift match AIS?

```python
def ais_state(track, when):
    st = shared_ais_state(track, when, TO_UTM, MAX_GAP)
    if st is None or np.isnan(st["ve"]):
        return None
    st["ais_x"], st["ais_y"] = st.pop("x"), st.pop("y")
    return st
```
The AIS interpolation at **this ship's own** imaging time is shared with the Doppler matcher:
it lives in `straitwatch.doppler_match.ais_state` (explained in §19) and is imported here under the name
`shared_ais_state`. This wrapper skips ships without a usable speed and course, since the check needs v_r.
It also renames x, y to `ais_x`, `ais_y`: `dict.pop` removes a key and returns its value.
(Moving the function changed none of the 289 rows of `doppler_check.csv`.)

```python
def scene_rows(scene, dets):
    geom = SceneGeometry(SAFE_DIR / f"{scene}.SAFE.zip")
    m = dets[(dets["scene"] == scene) & dets["mmsi"].notna()]
    g = geom.at(m["x"].values, m["y"].values)
    ais = pd.read_parquet(AIS_DIR / f"aisdk-{day}.parquet", columns=[...])
    ais = ais[... time window ... & ais["mmsi"].isin(m["mmsi"].astype("int64"))]
    tracks = dict(tuple(ais.groupby("mmsi")))
```
Per scene: geometry at every **matched** detection (those with an MMSI), then the day's AIS,
cut down to a time window and to the ships we need. `dict(tuple(groupby))` makes a lookup
{mmsi: that ship's reports}. Reading only 6 columns of the parquet file keeps it fast.

```python
        for (_, d), (_, gi) in zip(m.iterrows(), g.iterrows()):
```
Walks the detections and their geometry rows side by side. Each row saved in the table has
scene, mmsi, type, the detection and AIS positions, velocity, R, V, θ, heading and
`dt_mid_s` (seconds from the scene's middle).

```python
def bootstrap_theilsen(x, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        s, c, *_ = stats.theilslopes(y[i], x[i])
```
The **bootstrap** (math §20): `integers` draws N indices with repeats, i.e. a resampled data set.
Refit 2,000 times and the 2.5th–97.5th percentiles are the 95% interval. The fixed `seed` makes
the numbers repeatable. `s, c, *_` keeps the first two outputs and drops the rest.

```python
def robust_z(r):
    mad = 1.4826 * np.median(np.abs(r - med))
    return (r - med) / mad
```
How unusual each residual is, using the median and the MAD instead of mean and standard deviation,
so the outliers we are looking for don't inflate the yardstick.

```python
    t["dx"], t["dy"] = t["det_x"] - t["ais_x"], t["det_y"] - t["ais_y"]
    t["obs_az"], t["obs_rg"] = decompose_offset(t["dx"], t["dy"], t["heading"])
    t["vr_ais"] = radial_velocity(t["ve"], t["vn"], t["heading"], t["theta"])
    t["pred_az"] = predicted_azimuth_shift(t["vr_ais"], t["R"], t["V"])
    t["vr_sar"] = radial_velocity_from_shift(t["obs_az"], t["R"], t["V"])
    t["resid_az"] = t["obs_az"] - t["pred_az"]
    t["outlier"] = np.abs(robust_z(t["resid_az"].values)) > OUTLIER_Z
```
The heart of the check, one column per step, for all 289 pairs at once: offset, split into
along-/across-track, the AIS radial speed, the shift it predicts, the radial speed the
**image** implies, the leftover, and the outlier flag. Saved to `data/processed/doppler_check.csv`.

```python
    slope, icpt, lo, hi = stats.theilslopes(y, x)
    sig_rg = 1.4826 * np.median(np.abs(g["obs_rg"] - g["obs_rg"].median()))
    k = (t["V"] / t["R"]).median()
```
The statistics printed: Theil–Sen fit, Pearson (straight-line) and Spearman (rank) correlations,
RMSE of v_r, the spread of the range **control**, and the precision floor: a distance error
times `k` = V/R gives a speed error (10 m → 0.09 m/s).

`plots` draws the three figures in `outputs/`: observed vs predicted shift with the 1:1 line
(`doppler_predicted_vs_observed.png`), SAR vs AIS radial speed (`doppler_speed_sar_vs_ais.png`),
and the residual histogram next to the range control, plus residual vs speed
(`doppler_residuals.png`). Outliers are orange crosses.
The legend counts each group. Outliers that fall beyond the axis limits are clipped onto the edge
(`.clip(-lim, lim)`, and `clip_on=False` so the marker isn't cut in half). The legend says how many, so no point
silently disappears. Each figure is described in [`figures.md`](figures.md).
Run with `python scripts/doppler_check.py` (about 4 s).

## 19. `src/straitwatch/doppler_match.py`: pairing detections with AIS, Doppler included

The physics and statistics are in `math.md` §21. The old matcher (§6) stays in `detect.py`
for comparison (`--matcher radius`).

```python
@dataclass
class MatchParams:
    sigma_az0: float = 25.0
    ...
    gate_prob: float = 0.999
    apply_lag: bool = False

    @property
    def gate(self) -> float:
        return float(chi2.ppf(self.gate_prob, df=2))
```
A **dataclass** is a class that mostly holds named values. Python writes `__init__` for it from
the list of fields, with these defaults. The real values come from `configs/doppler_match.toml`,
fitted by §20. `@property` makes `p.gate` look like a value but compute it: `chi2.ppf` is the inverse of the
chi-square distribution, the d² that keeps 99.9% of correct pairs (13.8).

```python
    @classmethod
    def from_toml(cls, path):
        cfg = tomllib.load(fh)["match"]
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in cfg.items() if k in names})

    def to_toml(self, path, header=""):
        for k, v in asdict(self).items():
            lines.append(f"{k} = {str(v).lower() if isinstance(v, bool) else repr(v)}")
```
`from_toml` builds the parameters from the `[match]` table of the config, ignoring unknown keys.
A `@classmethod` receives the class (`cls`) instead of an object, so it can create one.
`to_toml` writes them back. `asdict` turns the dataclass into a dict; booleans become TOML's
`true`/`false`, numbers use `repr`.

```python
SOG_NOT_AVAILABLE = 102.2
COG_NOT_AVAILABLE = 360.0

def _clean(r):
    if pd.isna(sog) or sog >= SOG_NOT_AVAILABLE: sog = np.nan
    if pd.isna(cog) or cog >= COG_NOT_AVAILABLE: cog = np.nan
```
AIS has special values meaning "unknown": 102.3 knots and 360°. They are turned into NaN so they
can never be taken for a real speed or course.

```python
def ais_state(track, when, to_map, max_gap=pd.Timedelta(minutes=5)):
    before, after = track[track["timestamp"] <= when], track[track["timestamp"] >= when]
    a, b = before.iloc[-1], after.iloc[0]
    if when - a["timestamp"] > max_gap or b["timestamp"] - when > max_gap:
        return None
    f = 0.0 if span == 0 else (when - a["timestamp"]).total_seconds() / span
    lat = a["lat"] + f * (b["lat"] - a["lat"])
```
Same linear interpolation as `ais_match.positions_at` (§5), but at **this ship's own**
imaging time, not the scene's middle. Reports more than 5 min away are refused.

```python
    def vec(r):
        sog, cog = _clean(r)
        if np.isnan(sog) or np.isnan(cog):
            return None
        lon2, lat2, _ = GEOD.fwd(lon, lat, cog, 100.0)
        x2, y2 = to_map.transform(lon2, lat2)
        return sog * KNOT * (x2 - x) / 100.0, sog * KNOT * (y2 - y) / 100.0
```
Velocity **in the map grid**. `Geod.fwd` walks 100 m along the true course on the Earth's
ellipsoid. Both points are projected to UTM, and the difference gives the direction in grid
coordinates, so the ~2° grid rotation is handled without working it out by hand.

```python
    va, vb = va or vb, vb or va
    if va is None:
        sogs = [s for s in (_clean(a)[0], _clean(b)[0]) if not np.isnan(s)]
        ve = vn = np.nan
        sog, cog = (float(np.mean(sogs)) if sogs else np.nan), np.nan
    else:
        ve, vn = va[0] + f * (vb[0] - va[0]), va[1] + f * (vb[1] - va[1])
```
If one report has no speed or course, the other is used for both (`x or y` gives y when x is `None`).
If neither has both, the velocity is NaN, but a speed alone is still kept: it limits how big the
shift can be. Velocities are interpolated as **vectors**, so courses of 359° and 1° average to north, not south.

```python
def ship_states(ships, ais, geom, max_gap=...):
    t0 = geom.at(ships["x"].values, ships["y"].values)["azimuth_time"]
    tracks = dict(tuple(near.groupby("mmsi")))
    for (_, s), when in zip(ships.iterrows(), t0):
        st = None if pd.isna(when) else ais_state(tracks.get(s["mmsi"]), when, to_map, max_gap)
        if st is None:
            st = {"x": s["x"], "y": s["y"], "ve": np.nan, "vn": np.nan, "sog": s.get("sog", np.nan), ...}
```
For every AIS ship of the labels file (its position at the scene's middle), look up **when** the
radar imaged that spot (`geom.at`, §17), then re-interpolate its AIS track at that moment. Ships
whose track can't be interpolated keep their mid-scene position with no velocity, so they get the
wide no-course gate instead of disappearing. `tracks.get` returns `None` for a ship with no reports.

```python
    g = geom.at(out["x"].values, out["y"].values)
    out["R"], out["V"] = g["slant_range"].values, geom.sat_speed
    out["theta"], out["heading"] = g["incidence"].values, g["heading"].values
    return out[np.isfinite(out["R"]) & np.isfinite(out["heading"])]
```
The geometry at each ship's own position: slant range, satellite speed, incidence, and the local
flight direction in the map frame. Ships outside the image's geolocation grid (NaN) are dropped.

```python
def predict(states, p):
    ae, an = azimuth_unit(s["heading"].values)
    re, rn = range_unit(s["heading"].values)
    has_v = np.isfinite(s["ve"].values) & np.isfinite(s["vn"].values)
    ve, vn = np.where(has_v, s["ve"], 0.0), np.where(has_v, s["vn"], 0.0)
    v_az, v_rg = ve * ae + vn * an, ve * re + vn * rn
    k = s["R"].values / s["V"].values
    shift = -k * v_rg * sin_t
```
For all ships at once: the two unit vectors, the velocity split into along- and across-track
parts (dot products), and the Doppler shift −(R/V)·v_r with v_r = v_rg·sin θ (§16, §20).
`np.where(cond, a, b)` picks a where cond is true, else b: unknown velocities are set to 0 here
and handled separately below.

```python
    lag = p.lag_s if p.apply_lag else 0.0
    var_lag = p.sigma_lag_s**2 + (0.0 if p.apply_lag else p.lag_s**2)
    d_az = shift + p.bias_az + lag * v_az
    d_rg = p.bias_rg + lag * v_rg
```
The predicted offset from the AIS point, along and across the track. If the lag is not corrected,
its mean size is added to the uncertainty instead (math §21).

```python
    speed = np.hypot(ve, vn)
    cos2 = np.where(speed > 0, (v_rg / np.where(speed > 0, speed, 1.0))**2, 1.0)
    var_vr = sin_t**2 * (cos2 * (p.sigma_sog_kn * KNOT)**2
                         + v_az**2 * np.radians(p.sigma_cog_deg)**2)
    s_aa = p.sigma_az0**2 + k**2 * var_vr + var_lag * v_az**2
    s_rr = p.sigma_rg0**2 + var_lag * v_rg**2
    s_ar = var_lag * v_az * v_rg
```
The covariance, written out entry by entry. `cos2` is cos²α = (v_rg/speed)², and s·sin α is just v_az.
The inner `np.where` avoids dividing by zero for ships standing still: for them the worst case cos²α = 1
is used. `s_aa`, `s_rr` are the variances along and across, and `s_ar` is the covariance between them
(from the lag spreading the position along the ship's own course).

```python
    vmax = np.where(np.isfinite(sog), sog, p.max_speed_kn) * KNOT
    a = k * vmax * sin_t
    s_aa = np.where(has_v, s_aa, p.sigma_az0**2 + a**2 / 3 + var_lag * vmax**2)
```
No velocity: the shift lies somewhere in ±a, where a uses the reported speed (or 30 kn). The
variance of a uniform spread over ±a is a²/3. The predicted shift is set to 0 (just the biases).

```python
    return pd.DataFrame({"px": s["x"].values + d_az * ae + d_rg * re, ...})
```
The predicted map position = AIS point + along-track part × along unit vector + across part × across unit vector.

```python
def mahalanobis2(dx, dy, pr):
    a = dx * ae + dy * an
    b = dx * re + dy * rn
    det = s_aa * s_rr - s_ar**2
    return (s_rr * a**2 - 2 * s_ar * a * b + s_aa * b**2) / det
```
`dx, dy` is a table with one row per detection and one column per ship. Each ship's vectors and
variances are 1-D arrays, which NumPy **broadcasts** across the rows. So this one expression computes
d² for every detection–ship pair at once. The formula is the inverse of the 2×2 covariance, written out.

```python
    cost = d2 + logdet[None, :]
    cost = np.where(d2 <= p.gate, cost, big)
    dummy = np.full((n, n), big)
    np.fill_diagonal(dummy, p.gate)
    rows, cols = linear_sum_assignment(np.hstack([cost, dummy]))
```
The heart of `match_ais_doppler`: cost = d² + ln(det Σ / det Σ₀), with pairs outside the gate made
impossible (`big`). `np.hstack` glues the n×n "stay unpaired" block to the right of the cost matrix.
Detection i's own dummy column costs exactly the gate; every other dummy is impossible.
`linear_sum_assignment` (the Hungarian algorithm, §9) then gives each detection either a ship or its
dummy, whichever makes the total cost smallest. `[None, :]` turns the per-ship array into one row,
so it is added to every detection's row.

```python
    for r, c in zip(rows, cols):
        if c >= len(states) or cost[r, c] >= big:
            continue
        out.loc[out.index[r], [...]] = [s["mmsi"], ..., float(np.hypot(dx[r, c], dy[r, c])),
                                        float(d2[r, c]), float(pr["shift_az"].iloc[c])]
```
Column numbers from `len(states)` on are dummies: those detections stay unpaired. The others get
the ship's label plus three diagnostics: `match_resid` (distance to the predicted position),
`match_d2`, and `pred_shift`. `match_dist` is still the distance to the raw AIS point, as before.

```python
def neg_log_likelihood(pairs, p):
    st = pairs.assign(x=0.0, y=0.0)
    pr = predict(st, p)
    d2 = mahalanobis2(pairs["dx"].values - pr["px"].values, pairs["dy"].values - pr["py"].values, pr)
    return float(0.5 * np.sum(d2 + logdet + 2 * np.log(2 * np.pi)))
```
For the fit: put every ship's AIS point at (0, 0), so `px, py` is the predicted *offset*, and
compare it with the observed offset `dx, dy` (detection − AIS) of correct pairs. The sum is
−log L of a 2-D Gaussian (math §21). It reuses `predict` and `mahalanobis2`, so the fit and the
matcher can never use different models.

```python
def fit_noise_model(pairs, base=None, fix=None):
    free = [n for n in _FREE if n not in fix]
    def unpack(z):
        vals = {n: (np.exp(np.clip(v, -8, 8)) if n in _LOG else v) for n, v in zip(free, z)}
        return MatchParams(**{**asdict(base), **fix, **vals, "apply_lag": True})
    for _ in range(10):
        res = minimize(lambda z: neg_log_likelihood(pairs, unpack(z)), z0, method="Nelder-Mead", ...)
        if best is not None and best.fun - res.fun < 1e-3:
            break
        best, z0 = res, res.x
```
The optimiser works on a plain list of numbers `z`; `unpack` turns it back into parameters.
- Sigmas are optimised as their **logarithm** and turned back with `exp`, so they can never go negative.
  `clip` keeps them between e⁻⁸ and e⁸ so a wild step can't overflow.
- `{**a, **b}` merges dicts, the later ones winning: defaults, then fixed values, then the free ones.
- **Nelder–Mead** searches without derivatives by moving a small simplex (7 points in 6 dimensions) downhill.
  It can stall, so it is restarted from the best point until −log L improves by less than 0.001.
  (The first version without restarts gave values outside their own bootstrap intervals.)

## 20. `scripts/calibrate_matcher.py`: fit the noise model, write the config

```python
pairs = t[~t["outlier"]].reset_index(drop=True)
base = MatchParams(sigma_cog_deg=SIGMA_COG_DEG, sigma_sog_kn=SIGMA_SOG_KN)
fix = {"sigma_cog_deg": SIGMA_COG_DEG}
fit, nll = fit_noise_model(pairs, base, fix)
fit0, nll0 = fit_noise_model(pairs, base, {**fix, "lag_s": 0.0})
lr = 2 * (nll0 - nll)
```
Fits the 278 correct pairs from `doppler_check.csv` twice: once freely, once with the lag forced to 0.
`lr` is the likelihood-ratio statistic, and `chi2.sf(lr, 1)` its p-value (`sf` = 1 − cdf, the chance of
a value this big if the lag were not real). The course error is fixed: the data can't separate it from the lag spread.

```python
for _ in range(args.boot):
    i = rng.integers(0, len(pairs), len(pairs))
    b, _ = fit_noise_model(pairs.iloc[i].reset_index(drop=True), fit, fix)
```
The bootstrap (§20): refit on resampled pairs, starting from the best fit so each refit is quick.
100 refits take about a minute.

```python
out = replace(fit, apply_lag=False, **{k: round(float(getattr(fit, k)), 3) for k in REPORT})
out.to_toml(CONFIG, header=...)
```
`dataclasses.replace` copies the fitted parameters with some fields changed: the lag correction
switched off (the default decided in §21), and values rounded to plain floats. They are written to
`configs/doppler_match.toml`, with a header saying where they came from. Run it again whenever
`doppler_check.csv` changes (e.g. after re-processing all scenes).

## 21. `scripts/compare_matchers.py`: old vs new matcher on the processed images

```python
def open_sea(ships, scene):
    with rasterio.open(S1 / f"{scene}_vv_db.tif") as img:
        valid = np.array([np.isfinite(v[0]) for v in img.sample(xy)])
    with rasterio.open(S1 / "sea_mask.tif") as m:
        sea = np.array([v[0] == 1 for v in m.sample(xy)])
```
The same "open sea" rule as `detect_ships.py`: inside the shared sea mask and on a valid pixel of
this image. `sample` reads just the pixels under the given (x, y) points instead of the whole 270 MB image.

```python
    old = allv[allv["scene"] == scene].reset_index(drop=True)
    new, lag, states = scene_compare(scene, old, params)
    new.to_csv(OUT_DIR / f"{scene}.csv", index=False)
```
The detections are those already in `detections_all.csv`: nothing is detected again, so old and
new differ **only** in the pairing. `scene_compare` drops the old pairing columns and pairs again,
once without and once with the lag correction. The new pairing goes to
`data/processed/labels_doppler/<scene>.csv`; the existing labels and detections are not touched.

```python
    po = set(zip(old.loc[o, "scene"], old.loc[o, "det_id"], old.loc[o, "mmsi"]))
    pn = set(zip(...))
    kept = po & pn
    moved = {k for k in ship_o if k in ship_n and ship_o[k] != ship_n[k]}
    other_ship = {k for k in det_o if k in det_n and det_o[k] != det_n[k]}
```
Pairs are compared as **sets** of (scene, detection number, ship). `&` is the set intersection:
pairs in both. Two different kinds of re-pairing are counted. A **ship** can move to another
detection (`ship_o` maps (scene, ship) → detection). A **detection** can get another ship
(`det_o` maps (scene, detection) → ship). The first counts as the same label on a different blob;
the second is a label change.

```python
    tr_o = training_rows(old).set_index(["scene", "det_id"])
    both = tr_o.index.intersection(tr_n.index)
    cls_change = (tr_o.loc[both, "cls"] != tr_n.loc[both, "cls"]).sum()
```
What the CNN would see: `training_rows` (§12) keeps the paired, non-static detections with a length
and gives each a class. Rows present in both versions are compared class by class; the rest are rows
that leave or join the training set.

`plot` draws `outputs/matcher_comparison.png` (described in [`figures.md`](figures.md)):
- **Left**: three histograms of the residual distance.
- **Right**: the ship that moved to another detection with the biggest predicted shift (`pick_example`).
  It shows the AIS point, the arrow to the prediction, both detections, and the 99.9% gate ellipse.
  The ellipse's covariance is rotated from (along, across) into map coordinates with M Σ Mᵀ (M has the
  two unit vectors as columns). `eigh` gives its axes, whose lengths are √eigenvalue × √gate.

## 22. Project setup files

### The layout, and the rule behind it

| Folder | What lives there | In git? |
|---|---|---|
| `src/straitwatch/` | the reusable Python package (the real logic) | yes |
| `scripts/` | small command-line entry points that call the package | yes |
| `configs/` | settings in TOML files (areas, URLs, folders, fitted parameters) | yes |
| `tests/` | automated tests run with `pytest` | yes |
| `docs/` | this file, `math.md`, `figures.md` | yes |
| `data/`, `outputs/`, `models/` | downloads, processed data, figures, trained weights | **no** (too big, re-creatable) |
| `logs/` | log files written while programs run | no |
| `.env` | your secret keys and passwords | **no, never** |

**Design rule used everywhere:** logic in `src/`, settings in `configs/`, thin scripts in `scripts/`.
To change the area of interest you edit a TOML file, not code, and the same functions can be reused
from notebooks.

### `environment.yml` and `environment.lock.yml`

```yaml
name: straitwatch
channels:
  - conda-forge
dependencies:
  - python=3.11
  - numpy
  ...
  - pip:
      - --extra-index-url https://download.pytorch.org/whl/cu128
      - torch==2.15.0
      - torchvision==0.29.2
```
`environment.yml` is the **recipe**: the packages the project needs, mostly without versions, so
`conda env create -f environment.yml` gets current ones. PyTorch comes from pip, pointed at the
PyTorch index for CUDA builds. Torch and torchvision are **pinned** (`==`): the first install pulled a
different CUDA build than the index suggested, which showed that an unpinned line can give a different
environment next time.

`environment.lock.yml` is the **snapshot**: `conda env export --no-builds` wrote the exact version of
every installed package (conda and pip). The recipe says what we want; the lock says what we had
when it worked, so the environment can be rebuilt identically.

### `pyproject.toml`

```toml
[project]
name = "straitwatch"
requires-python = ">=3.11"

[tool.setuptools.packages.find]
where = ["src"]
```
Makes `src/straitwatch` an installable package (the *src layout*: the code sits in `src/`, not at the top
of the repo). `pip install -e .` installs it in **editable** mode: Python is told where the folder is
instead of copying it, so code edits take effect at once and every script can `import straitwatch`.

### `.gitignore`

```text
data/
.env
outputs/
models/
logs/
*.tif
*.SAFE/
__pycache__/
...
```
Files git must never track: data, figures, model weights and logs (big and re-creatable), satellite
files, Python caches, editor swap files, and above all `.env`.

### `.env.example`

```text
AISSTREAM_API_KEY=
CDSE_USERNAME=
CDSE_PASSWORD=
```
A template that lists **which** secrets exist, with no values. Copy it to `.env` and fill it in.
`.env.example` is in git; `.env` is not. The aisstream key is read by the recorder (§9); the
Copernicus login by the image downloader (§3).

### `configs/dma_ais.toml`

```toml
[source]
base_url = "http://aisdata.ais.dk.s3.eu-central-1.amazonaws.com"

[aoi]
lat_min = 55.30
lat_max = 56.30
lon_min = 12.20
lon_max = 13.10

[output]
raw_dir = "data/raw/dma_ais"
processed_dir = "data/processed/dma_ais"
```
Where the Danish AIS archive lives, the Øresund box (55.3–56.3 °N, 12.2–13.1 °E), and where to put
the zips and Parquet files. The same `[aoi]` box is used to search for satellite images (§2) and to
crop them (§4). Change the area here.

### `configs/ais.toml`

```toml
[aoi]
lat_min = 37.80
lat_max = 38.40
lon_min = 15.30
lon_max = 15.80

[stream]
url = "wss://stream.aisstream.io/v0/stream"
message_types = ["PositionReport", "StandardClassBPositionReport",
                 "ExtendedClassBPositionReport", "ShipStaticData", "StaticDataReport"]

[output]
dir = "data/raw/ais"
```
The live recorder's settings (§9): the target strait box, the websocket address, and which AIS
messages to ask for. Position reports give where a ship is; `ShipStaticData` (class A) and
`StaticDataReport` (class B, small boats) give its name, type and size.

### `configs/doppler_match.toml`

The noise model of the Doppler-aware matcher (§19): position noise, biases, AIS lag, gate.
It is **written by `scripts/calibrate_matcher.py`** (§20), with a header saying which data it was
fitted on. Don't edit it by hand: re-run the calibration instead, so the numbers always match the data.

### `scripts/search_s1.py`

```python
aoi = load_config(args.config)["aoi"]
df = search(aoi, args.start, args.end)
df = df[df["aoi_coverage"] >= args.min_coverage].reset_index(drop=True)
df.to_csv(out, index=False)
```
Example: `python scripts/search_s1.py 2026-10-01 2026-11-23 --min-coverage 0.9`. It takes the area
from `configs/dma_ais.toml`, searches the catalogue (§2), keeps scenes covering at least the given
fraction of the box, and saves `data/processed/s1_catalog.csv`, which `download_s1.py` reads (§3).
`reset_index(drop=True)` renumbers the kept rows 0, 1, 2…

### `scripts/record_ais.py`

```python
parser.add_argument("--config", default="configs/ais.toml")
args = parser.parse_args()
return record(args.config)
```
A thin wrapper: it reads an optional `--config` and calls `record` (§9). The exit code `record`
returns (0, 2 or 3) goes back to the shell through `sys.exit`.

### `scripts/setup_structure.sh`

The one-off script that created the project skeleton on day one (`set -euo pipefail`, see §11, makes
it stop at the first error). In order it:
1. creates the folders (`src/straitwatch`, `scripts`, `configs`, `data/raw`, `data/processed`, `tests`, `docs`…);
2. writes `src/straitwatch/__init__.py`, `pyproject.toml`, `.gitignore`, `.env.example` and a first `README.md` with heredocs (`cat > file <<'EOF' … EOF`);
3. runs `pip install -e .` inside the `straitwatch` conda environment (`conda run -n straitwatch …`);
4. reads the installed torch and torchvision versions and pins them in `environment.yml` with `sed`, then exports `environment.lock.yml`;
5. runs `git init` and makes the first commit, but only if a git name and email are set.

It is kept as a record of how the project was set up. Running it again would overwrite those files
with their first versions, so don't.


---

## 23. `src/straitwatch/s1_crop.py`: radiometric calibration (σ0)

Until now every crop held `20·log10(DN)`: the raw number the satellite stores, in dB. That number
depends on the instrument's gain, which changes across the swath (with the viewing angle) and a
little between satellites. **Calibration** turns it into σ0, the physical backscatter
(math.md §22). Three additions do it.

```python
def calibration_lut(safe_zip, pol="vv"):
    with zipfile.ZipFile(safe_zip) as zf:
        hits = [n for n in zf.namelist()
                if "/annotation/calibration/calibration-" in n and f"-{pol.lower()}-" in n]
        ...
        root = ET.fromstring(zf.read(hits[0]))
    vectors = root.findall(".//calibrationVector")
    lines = np.array([int(v.find("line").text) for v in vectors])
    pixels = np.array(vectors[0].find("pixel").text.split(), dtype=float)
    A = np.array([v.find("sigmaNought").text.split() for v in vectors], dtype=float)
    return lines.astype(float), pixels, A
```
- Every SAFE zip has, per polarisation, an XML file `annotation/calibration/calibration-….xml`.
  `zf.read` reads it straight from the zip (no unpacking) and `ET.fromstring` parses the XML into a tree.
- The file holds about 27 `calibrationVector`s, one every ~1000 image rows. Each lists the columns
  (`pixel`: 0, 40, 80, …) and the gain `sigmaNought` at those columns. Stacked, they make a small table
  `A[i, j]` = gain at row `lines[i]`, column `pixels[j]`.
- `.split()` cuts the space-separated text into strings; `dtype=float` turns them into numbers.

```python
def sigma0_gain(lut, win):
    lines, pixels, A = lut
    interp = RegularGridInterpolator((lines, pixels), A, bounds_error=False, fill_value=None)
    rows = np.arange(win.row_off, win.row_off + win.height, dtype=float)
    cols = np.arange(win.col_off, win.col_off + win.width, dtype=float)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return (interp(np.stack([rr.ravel(), cc.ravel()], axis=1)).reshape(rr.shape) ** 2)
```
- The table only has a value every 40 columns and ~1000 rows, so we **interpolate**: for each pixel of
  our window, `RegularGridInterpolator` blends the 4 surrounding table values (bilinear, math.md §4 in 2D).
- `bounds_error=False, fill_value=None` lets it extrapolate a little past the last table row instead of failing.
- `meshgrid` builds the (row, col) of every window pixel; `ravel` flattens them into a list of points;
  `reshape` puts the answers back into image shape. We return `A²`, which is what the formula divides by.

```python
if calibrate:
    data = data ** 2 / sigma0_gain(calibration_lut(safe_zip, pol), win)
...
db = 10 * np.log10(dst) if calibrate else 20 * np.log10(dst)
```
- `σ0 = DN² / A²` (math.md §22). We square *before* reprojecting, so the bilinear resampling averages
  **power** (the physical quantity), not amplitude.
- Power goes to dB with `10·log10`; amplitude used `20·log10` (math.md §2: same thing, since power = amplitude²).
- `calibrate=False` (the default) gives exactly the old output, so detection is unchanged.

## 24. `scripts/calibrate_scenes.py`: σ0 crops for every scene

```python
scenes = sorted(p.name.removesuffix("_vv_db.tif") for p in s1.glob("*_vv_db.tif"))
for i, scene in enumerate(scenes, 1):
    for pol in args.pols:
        out = s1 / f"{scene}_{pol}_s0.tif"
        if out.exists():
            continue
        crop_to_aoi(safe_zip, aoi, out, pol=pol, calibrate=True)
```
For every scene that already has a detection crop, it writes `<scene>_vv_s0.tif` and `<scene>_vh_s0.tif`.
`crop_to_aoi` uses the same `utm_grid(aoi)`, so all three files share one 10 m grid: the `(row, col)` of a
detection in `_vv_db.tif` is the same spot in the σ0 files, and the chips line up without redoing detection.
Files that exist are skipped, so the script can be stopped and restarted. About 15 s per file, 25 min for 46 scenes.

## 25. `src/straitwatch/chips.py` and `scripts/make_chips.py`: new chip options

```python
SEA_REF_DB = {"vv": -15.0, "vh": -25.0}

def normalise_absolute(chip, pol):
    return ((chip - SEA_REF_DB[pol]) / 10.0).astype(np.float32)
```
The old `normalise` subtracts each chip's **own median** (the local sea), so only *relative* brightness
survives. `normalise_absolute` subtracts a **fixed** typical sea level instead (−15 dB for VV, −25 dB for VH),
so a ship that reflects 10 dB more stays 10 dB brighter. That only makes sense on calibrated σ0, which is
why `make_chips.py` refuses `--norm absolute` without `--source s0`. Dividing by 10 keeps the numbers
around −1…+4, a comfortable range for the network (math.md §15).

```python
def measure_blob(chip, threshold_db=8.0, search=5, pixel_m=10.0):
    bright = chip > np.median(chip) + threshold_db
    c = chip.shape[0] // 2
    box = np.s_[c - search:c + search + 1, c - search:c + search + 1]
    if not bright[box].any():
        return pixel_m, pixel_m
    labels, _ = ndimage.label(bright, structure=np.ones((3, 3)))
    local = np.where(bright[box], chip[box], -np.inf)
    r, k = np.unravel_index(np.argmax(local), local.shape)
    rows, cols = np.nonzero(labels == labels[c - search + r, c - search + k])
    cov = np.cov(np.stack([rows, cols]).astype(float))
    lam = np.sort(np.linalg.eigvalsh(cov))[::-1]
    length, width = np.sqrt(12 * np.maximum(lam, 0) + 1) * pixel_m
```
Measures the ship's length and width in metres, straight from the image:
1. `bright`: pixels more than 8 dB above the chip's median sea level.
2. `np.s_[…]` is a reusable slice: the 11×11 box around the centre. If nothing there is bright, we return one pixel (10 m × 10 m).
3. `ndimage.label` gives each connected group of bright pixels its own number (`structure=np.ones((3, 3))` counts diagonal neighbours as connected).
4. In the centre box we find the brightest bright pixel (`argmax`; non-bright pixels are set to −∞ so they never win) and keep **its** group: that's the ship, not a neighbour.
5. `np.cov` of the pixel rows and columns is a 2×2 matrix; its two **eigenvalues** are the spread along the
   object's long and short axes, whatever its heading. `eigvalsh` is the version for symmetric matrices.
6. `sqrt(12·λ + 1) × 10 m` turns a spread into a length (math.md §24).

In `make_chips.py`:
```python
for pol in args.pols:
    name = f"{scene}_vv_db.tif" if args.source == "db" else f"{scene}_{pol}_s0.tif"
    layers.append(src.read(1))
...
cut = [cut_chip(img, r["row"], r["col"], args.size) for img in layers]
meas.append(measure_blob(cut[0]))
chips.append(np.stack(cut))
```
- `--source db` reads the old raw-dB crop; `--source s0` the calibrated ones, one per `--pols` entry.
- Each detection is cut from every layer; `np.stack` puts them on top of each other, giving `(C, 64, 64)`:
  C = 1 for VV only, 2 for VV + VH (like a photo with two colours instead of three).
- If any layer has a gap (NaN) at that spot, the ship is skipped, so all experiments use the same ships.
- `meas` (length, width) is always measured on the first layer, VV, **before** normalisation.
- `--out` names the file, so several chip sets live side by side: `chips.npz` (original),
  `chips_s0.npz`, `chips_s0_abs.npz`, `chips_s0_vvvh.npz`, `chips_s0_vvvh_abs.npz`.

## 26. `src/straitwatch/model.py` and `scripts/train.py`: more inputs, several seeds, error bars

```python
def __init__(self, n_classes=4, in_ch=1, n_scalars=0):
    self.features = nn.Sequential(block(in_ch, 16), ...)
    self.class_head = nn.Linear(64 + n_scalars, n_classes)
    self.length_head = nn.Linear(64 + n_scalars, 1)

def forward(self, x, s=None):
    z = self.dropout(self.features(x))
    if self.n_scalars:
        z = torch.cat([z, s], dim=1)
    return self.class_head(z), self.length_head(z).squeeze(1)
```
- `in_ch`: the first convolution now takes 1 or 2 input layers. Each of its 16 filters gets a 3×3 window
  **per layer** (math.md §23), so with VV + VH it can learn "bright in VV *and* in VH".
- `n_scalars`: extra numbers per chip (here log length and log width). `torch.cat(…, dim=1)` glues them after
  the 64 image numbers, so the last layers see 66 numbers. The image part still has to learn everything
  else; the measured size is simply handed over (math.md §24).
- Dropout is applied to the image numbers only, not to the two measurements.

In `train.py`:
```python
S = np.log(d["meas"])
mu, sd = S[~test].mean(0), S[~test].std(0)
S = torch.tensor((S - mu) / sd, dtype=torch.float32)
```
Measured sizes are put on a log scale (like the length target, math.md §18) and **standardised**: minus the mean,
divided by the spread, so they're around 0 ± 1 like the image numbers. The mean and spread come from the
**training** ships only (`~test`); using the test ships would leak test information into training.

```python
for seed in args.seeds:
    model, pred, pred_len, hist = train_one(seed, ...)
    per_seed.append(scores_of(y_te, pred, true_len, pred_len))
```
`train_one` is the old training loop wrapped in a function. Each **seed** fixes the random start (initial
weights, shuffling, augmentation). Training 5 times with seeds 0–4 shows how much a score moves just from
luck: that's the "± seed sd".

```python
for _ in range(args.bootstrap):
    i = rng.integers(0, len(y_te), len(y_te))
    s = [scores_of(y_te[i], p[i], true_len[i], ln[i]) for p, ln in zip(preds, lens)]
    for k in names:
        boot[k].append(np.mean([x[k] for x in s]))
...
"ci95": [np.percentile(boot[k], 2.5), np.percentile(boot[k], 97.5)]
```
The **bootstrap** (math.md §25): draw 198 test ships *with replacement* (some twice, some not at all), rescore,
repeat 2000 times. The middle 95% of those scores is the interval caused by having only 198 test ships.
All seeds are rescored on the same draw, so the interval is for the seed-average.

Everything is saved in `outputs/runs/<tag>/metrics.json` (per-seed scores, summary, baselines, confusion matrix
summed over the 5 seeds) plus two figures. The confusion figure now shows **row fractions** (what share of
each true class went where), since the 5 seeds' counts are added together.

## 27. `scripts/compare_runs.py`: experiments side by side

```python
runs = [json.load(open(PROJECT_ROOT / "outputs/runs" / t / "metrics.json")) for t in args.tags]
...
ax.bar(x, means, ...)
ax.errorbar(x, means, yerr=[lo, hi], fmt="none", ecolor="k", capsize=4)
ax.scatter(..., [s[k] for s in r["per_seed"]], ...)
ax.axhline(runs[0]["baselines"][base], ls="--", ...)
```
Reads the `metrics.json` of each experiment, prints one table row per run and draws one panel per score:
the bar is the 5-seed mean, the black error bar the 95% bootstrap interval, the red dots the single seeds, and
the dashed line the simple rule (always Cargo, chance, always the median length). `yerr=[lo, hi]` lets the bar be
lopsided, because a bootstrap interval need not be symmetric.

## 28. `src/straitwatch/evaluate.py`: one scorer for every model

The scoring that used to live inside `train.py` moved here, so the CNN and the simple models
(§30) are scored by exactly the same code.

```python
def scores_of(y, pred, true_len, pred_len):
    per_class = [(pred[y == c] == c).mean() for c in np.unique(y)]
    return {"accuracy": ..., "balanced_accuracy": float(np.mean(per_class)),
            "length_mae_median": float(np.median(np.abs(pred_len - true_len)))}
```
`np.unique(y)` lists the classes present among these ships; for each, `pred[y == c] == c` asks
"of the ships that really are class c, which did we call c?", and `.mean()` turns that into a share (the
class's **recall**). Balanced accuracy is the mean of those shares.

```python
def summarise(y, true_len, preds, lens, n_boot=2000, seed=0):
    ...
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
```
The bootstrap from §26, moved here unchanged. `baselines(...)` returns the three simple rules
(always the most common class, chance, always the median length) and `confusion(...)` adds up the
confusion matrix over seeds; `np.add.at(conf, (y, p), 1)` adds 1 at every (true, predicted) pair,
counting repeated pairs correctly (plain `conf[y, p] += 1` would count a repeated pair only once).

## 29. `src/straitwatch/features.py`: nine numbers per ship

```python
FEATURE_NAMES = ["log_length", "log_width", "peak_vv", "peak_vh", "sea_vv", "sea_vh",
                 "contrast_vv", "ratio_vh_vv", "n_bright"]
```
Instead of 2 × 64 × 64 = 8192 pixel values, each ship is described by 9 numbers a radar person would
look at: size (from `measure_blob`, §25), how bright the brightest spot is in VV and VH, how bright the
sea around it is (the weather), how much the ship stands out, the VH/VV ratio at the ship (math.md §23),
and how many pixels are bright.

```python
r, k = np.unravel_index(np.argmax(vv[box]), vv[box].shape)
r, k = r + c - search, k + c - search
near = np.s_[r - 1:r + 2, k - 1:k + 2]
ratio = float(np.mean(vh[near] - vv[near]))
```
- `argmax` gives the position of the brightest VV pixel as one flat number; `unravel_index` turns it
  back into (row, column) inside the 11×11 centre box, and adding `c - search` moves it to chip coordinates.
- `near` is the 3×3 square around that peak. In dB, VH − VV is the log of the ratio VH/VV
  (math.md §2: log(a/b) = log a − log b). Averaging 9 pixels makes it less grainy (speckle, math.md §3).
- `np.log1p(n) = log(1 + n)` handles n = 0 without −∞.

```python
def features_from_abs_chips(X, pols, meas):
    vv = X[:, pols.index("vv")] * 10.0 + SEA_REF_DB["vv"]
```
The absolute chips store (σ0 dB − reference) / 10, so × 10 + reference gives σ0 in dB back.

## 30. `scripts/baseline_ladder.py`: simple models first

A **ladder** of models, from the simplest to the most flexible, all scored on the same 198 test ships:

```python
"ladder_length_rule": (DecisionTreeClassifier(max_depth=2, class_weight="balanced"), LinearRegression(), L),
"ladder_logreg": (make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", ...)), ...),
"ladder_forest": (RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced"), RandomForestRegressor(...)),
"ladder_boost": (HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200), ...),
```
Each rung is a pair (classifier, length regressor) plus the columns it may use:
- **length rule**: only the measured length. A depth-2 tree can draw at most 3 cut points, i.e. 4 length
  bands, each answering one class; length = a straight-line fit of log AIS length on log measured length.
- **logistic regression**: a weighted sum of the 9 numbers per class, then softmax (math.md §17 and §27).
  `StandardScaler` first puts every number on a 0 ± 1 scale; `make_pipeline` glues the two steps, so the
  scaling learnt on the training ships is reused unchanged on the test ships.
- **random forest**: 300 decision trees, each grown on a random resample of the ships, voting (math.md §27).
  `min_samples_leaf=3` stops a tree from making a rule for a single ship.
- **gradient boosting**: 200 small trees (depth ≤ 3) added one after another, each correcting the
  previous ones' mistakes a little (`learning_rate=0.05`).
- `class_weight="balanced"` weighs each class by 1/frequency, like the CNN's weighted loss (§14). The
  boosting classifier is given the same weights through `sample_weight=compute_sample_weight("balanced", ytr)`.

```python
clf.fit(Ftr[:, cols], ytr)
reg.fit(Ftr[:, cols], ltr)
preds.append(clf.predict(Fte[:, cols]))
lens.append(np.exp(reg.predict(Fte[:, cols])))
```
`fit` learns from the training ships, `predict` answers for the test ships. Lengths are learnt as log
metres (math.md §18) and turned back with `exp`. Five seeds change the randomness of the trees.
Every rung writes `outputs/runs/<tag>/metrics.json` and `test_predictions.npz`, like `train.py`, so
`compare_runs.py` and `paired_compare.py` treat them like CNN runs. The forest also saves
`importances`: how much each number helped its trees split the classes.

`--train-dates-frac`, `--dates-seed`, `--rungs` and `--suffix` exist for the learning curve (§32): they
pick the same random subsets of training dates as `train.py` does.

## 31. `scripts/paired_compare.py`: is B really better than A?

```python
order = np.lexsort((p["mmsi"], p["date"]))
```
Sorts the test ships by date, then MMSI, so ship number i is the same ship in every run.
`lexsort` sorts by the *last* key first, hence the reversed order.

```python
draws = [rng.integers(0, n, n) for _ in range(args.bootstrap)]
ref_boot = [seed_mean(ref, i) for i in draws]
...
diff = np.array([b[k] - a[k] for a, b in zip(ref_boot, boot)])
lo, hi = np.percentile(diff, [2.5, 97.5])
```
The same 5000 resamples of ships are used for the reference run and the challenger, and we look at the
**difference** on each resample (math.md §26). If the 95% interval of the difference excludes 0, the
improvement is unlikely to come from which ships happened to be in the test set. `p_not_better` is the
share of resamples where the challenger did not win. The script refuses to compare runs that were tested
on different ships.

`train.py` now also writes `test_predictions.npz` (every seed's class and length per test ship) for this.

## 32. `scripts/learning_curve.py` and the new `train.py` options

New `train.py` options:
- `--no-class-weights`: plain cross-entropy (`weight=None`), every ship counts the same.
- `--no-augment`: no random rotations/mirrors.
- `--train-dates-frac 0.5 --dates-seed 1`: keep a random half of the training **dates**:
  ```python
  train_dates = np.array(sorted(set(d["date"][~test])))
  chosen = rng.choice(train_dates, n, replace=False)
  use = test | np.isin(d["date"], chosen)
  ```
  Whole dates are dropped (not single ships), for the same reason the test is split by date (math.md §19).
  The test ships are always kept. `sorted` makes the date list the same on every run, so the same
  `--dates-seed` picks the same dates in `train.py` and `baseline_ladder.py`.

`learning_curve.py` reads the runs with 25%, 50% and 75% of the training dates (3 random subsets each)
plus the full run, and plots each score against the number of training ships, one line per model
(math.md §28).

## 33. `--calib-dates` in `train.py` and `baseline_ladder.py`

```python
calib = np.isin(d["date"], args.calib_dates)
train = ~test & ~calib
```
A third group of dates, besides training and test: the **calibration** set. The model never trains on
it; after training, its answers on these ships are saved in `outputs/runs/<tag>/calib_predictions.npz`
(probabilities and predicted lengths per seed). `test_predictions.npz` now also stores the test
**probabilities** (`probs`), not only the top answer. Both are what conformal prediction needs (§34).
Calibration dates used: 7 October dates (10-14, 10-15, 10-19, 10-21, 10-26, 10-27, 10-31, 170 ships), so
training drops from 998 to 828 ships. In the tree script, `clf.predict_proba` gives the probabilities
(the share of trees, or the boosted score turned into probabilities).

## 34. `src/straitwatch/conformal.py`: sets and intervals with a guarantee

```python
def conformal_quantile(scores, alpha):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return float(np.sort(scores)[k - 1])
```
Sorts the calibration scores and takes the k-th smallest, with k = ⌈(n+1)(1−α)⌉ (math.md §30 explains
the "+1"). With n = 170 and α = 0.1: k = ⌈171 × 0.9⌉ = 154. If k > n there are too few ships to promise that
confidence, so the threshold is infinite (every class goes in the set).

```python
def class_scores(probs, y):
    return 1.0 - probs[np.arange(len(y)), y]
```
`probs[np.arange(n), y]` picks, in row i, the column y[i]: the probability the model gave the **true**
class. 1 minus it is the "surprise" (the nonconformity score): 0.1 if the model was confident and right,
0.9 if it gave the truth only 10%.

```python
def calibrate_sets(probs_cal, y_cal, alpha=0.1, per_class=False, n_classes=None):
    s = class_scores(probs_cal, y_cal)
    if not per_class:
        return conformal_quantile(s, alpha)
    return np.array([conformal_quantile(s[y_cal == c], alpha) for c in range(n_classes)])

def prediction_sets(probs, qhat):
    q = np.broadcast_to(np.asarray(qhat, dtype=float), (probs.shape[1],))
    return (1.0 - probs) <= q[None, :]
```
- One threshold for everyone, or (`per_class=True`, "Mondrian") one threshold per true class, computed
  only from calibration ships of that class.
- `prediction_sets` returns a True/False table (ships × classes): a class is in the set if choosing it would
  not surprise the model more than the threshold. `broadcast_to` lets the same code take one threshold or four;
  `q[None, :]` lines the thresholds up with the columns.

```python
def calibrate_length(pred_len_cal, true_len_cal, alpha=0.1):
    return conformal_quantile(np.abs(np.log(pred_len_cal) - np.log(true_len_cal)), alpha)

def length_interval(pred_len, q):
    return pred_len * np.exp(-q), pred_len * np.exp(q)
```
For length, the surprise is the error in log metres, so the interval is a **factor**: q = 0.47 means
"between L / 1.6 and L × 1.6".

## 35. `scripts/conformal.py`: does the guarantee hold on the test dates?

```python
def ensemble(path):
    p = np.load(path)
    return p["y"], p["true_len"], p["probs"].mean(0), np.exp(np.log(p["lens"]).mean(0))
```
The 5 seeds are combined into one model: average probability per class, and the geometric mean of the
lengths (the mean of the logs, then `exp`). An average of several networks is usually better calibrated than any single one.

`evaluate_sets` measures, on the test ships: **coverage** (`sets[np.arange(n), y]`: is the true class in
the set?), overall and per class; the mean **set size**; how many ships get a **single** answer, and how
often that answer is right; and how many sets have 0, 1, 2, 3 or 4 classes (`np.bincount`). The same is done
for the length intervals (coverage and median width in metres). Then the whole thing is repeated for
confidence levels 50%–95% to draw the figure (math.md §30, figures.md).

## 36. `ResNetShip` in `model.py` and `--arch` in `train.py`: transfer learning

```python
net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
net.fc = nn.Identity()
```
`torchvision` builds ResNet-18 (18 layers, 11.7 million weights). With `IMAGENET1K_V1` it loads the weights learnt on
ImageNet: the file `resnet18-f37072fd.pth` (46.8 MB), downloaded once from download.pytorch.org into
`~/.cache/torch/hub/checkpoints/`. The `f37072fd` in its name is the start of its SHA-256 checksum, and torchvision
refuses a file that doesn't match. `weights=None` gives the same network with random weights (the control run).
ImageNet's last layer (`fc`, 512 numbers → 1000 photo classes) is replaced by `nn.Identity()`, a layer that passes its
input through unchanged, so the network now ends with 512 numbers per chip, and our two heads sit on top.

```python
if x.shape[1] == 2:
    x = torch.cat([x, x[:, 1:2] - x[:, 0:1]], dim=1)   # VV, VH, VH - VV
x = nn.functional.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
```
- The first ResNet layer expects 3 layers (red, green, blue). We give it VV, VH and VH − VV (the VH/VV ratio in dB,
  math.md §23), so the third layer carries real information. `x[:, 1:2]` keeps the layer axis (shape N×1×64×64)
  so `cat` can stack it.
- `interpolate` enlarges 64×64 to 128×128. ResNet halves the image 5 times (÷32): 64 px would leave a 2×2 map, too
  coarse; 128 px leaves 4×4. Enlarging adds no information, it just gives the layers room to work.

In `train.py`:
```python
if args.arch == "resnet18_imagenet":
    heads = [p for n, p in model.named_parameters() if not n.startswith("backbone")]
    opt = torch.optim.Adam([{"params": model.backbone.parameters(), "lr": args.lr},
                            {"params": heads, "lr": 10 * args.lr}], weight_decay=1e-4)
```
Two **parameter groups** with different step sizes: the pretrained backbone moves slowly (1e-4), so it adapts
without forgetting what it knows; the new heads (random at the start) learn 10× faster. `named_parameters`
lists every weight with its name (`backbone.layer1.0.conv1.weight`, `class_head.weight`…), which is how we split them.
`--arch resnet18_scratch` uses one group at 3e-4. Both ran 30 epochs, fixed in advance (no tuning on test scores).

## 37. `src/straitwatch/dark.py`: ruling out look-alikes

```python
def ambiguity_offsets(ground_speed, fm_rate, prfs):
    return np.abs(np.asarray(ground_speed)) * np.asarray(prfs) / np.abs(fm_rate)
```
The distance along track at which a bright ship leaves a faint "ghost" copy (math.md §32): one value per sub-swath
PRF (the radar sends pulses at a slightly different rate in each of its 3 sub-swaths).

```python
az, rg = dx * ax + dy * ay, dx * rx + dy * ry
much_brighter = opk >= c["peak_db"] + amb_db
for a in np.atleast_1d(amb_m):
    near_amb |= (np.abs(np.abs(az) - a) < amb_tol_m) & (np.abs(rg) < amb_range_tol_m)
```
For one candidate, `dx, dy` are its offsets to every other detection of the image. Projecting on the flight direction
`(ax, ay)` and the look direction `(rx, ry)` (dot products) gives the offsets in the satellite's frame. A ghost sits
about one ambiguity distance away **along track**, almost **0 across track**, and is much fainter (≥ 10 dB) than its parent.
`|=` is "or-equals": the flag becomes True if any of the PRF distances matches.

The other tests in `explain`:
- `fragment`: a brighter detection within 300 m (`d > 1` excludes the candidate itself).
- `ais_nearby`: an AIS ship that wasn't paired lies within 1.5 km.
- `edge`: within 1 km of the image border, where the AIS box stops.
- `weak`: fewer than 8 pixels.

`dark_candidate` is True when none of them applies. `first_reason` gives each detection a single label, the first
test in the list that explains it (the loop goes backwards so the earliest reason is written last and wins).

## 38. `scripts/dark_vessels.py`: candidates, injection test, classification

For each image: read the bounds of the crop, the geometry at the image centre (`SceneGeometry.at`: flight direction,
ground speed, FM rate, §17), and the three PRFs from the annotation XML (`prfs_of`, a regular expression that finds every
`<prf>…</prf>`). The unpaired AIS ships are those in `labels/<scene>.csv` whose MMSI was not paired.

```python
inj_rows.append(explain(real, D, free_ais, g["heading"], amb, bounds, ...))
```
The **injection test**: the same checks run on ships that *do* have AIS, as if it were missing. A real ship should
survive; the share that does is the checks' recall (math.md §32).

```python
dist = distance_transform_edt(src.read(1) > 0) * 10.0
```
`distance_transform_edt` gives, for every sea pixel, the distance to the nearest land pixel (in pixels, × 10 m).
It's stored as `dist_land_m`: not a reason to drop a detection, but a clue (harbours, marinas, piers).

The classifier part retrains the random forest of §30 on the training dates, takes per-class conformal thresholds and the
length threshold from the 7 calibration dates (§34), cuts σ0 VV and VH chips around every candidate, computes its 9
numbers (§29) and writes the top guess, the 90% type set (`Cargo/Tanker`…), and the 90% length interval to
`outputs/dark/dark_candidates.csv`. Three figures and `summary.json` go to `outputs/dark/` (figures.md).

## 39. `scripts/download_batch.sh`: a big download that can't fill the disk

```bash
free_gb() { df --output=avail -BG . | tail -1 | tr -dc '0-9'; }
```
`df` reports the free space of the disk holding the project; `--output=avail -BG` asks only for the free space in GB,
`tail -1` drops the header line and `tr -dc '0-9'` deletes every character that isn't a digit, leaving e.g. `236`.

```bash
need=$(python -c "import math; print(math.ceil($size) + $MIN_FREE_GB)")
if (( $(free_gb) < need )); then
  echo "$(date +%T) STOP: ..."; break
fi
```
Before each Sentinel-1 image the script checks that, after downloading it (its size, rounded up), at least `MIN_FREE_GB`
(50) would still be free. If not, it stops instead of filling the disk. `(( … ))` is bash arithmetic.

```bash
mapfile -t DAYS < <(python -c "...")
for ((s = 0; s < STREAMS; s++)); do
  for ((i = s; i < ${#DAYS[@]}; i += STREAMS)); do mine+=("${DAYS[i]}"); done
  ais_stream "$s" "${mine[@]}" > "logs/batch_ais_${s}.log" 2>&1 &
done
```
`mapfile` reads the list of AIS days into an array. Days are dealt like cards: stream 0 gets days 0, 2, 4…, stream 1 gets
1, 3, 5…. Each stream runs in the background (`&`), downloading and filtering one day at a time with `--delete-zip`, so it
never holds more than one 570–820 MB zip. The final `wait` waits for both streams. The AIS filter reads each day's CSV in
chunks (§1), so RAM stays low however big the file.

## 40. `scripts/make_unlabelled_chips.py`: chips without labels

```python
dets = dets[~dets["date"].isin(DEFAULT_TEST + CAL)]
```
Only training dates: no test or calibration ship may influence any training step, not even without its label.
`CAL` now lives in `scripts/conformal_dates.py`, so every script uses the same 7 dates.

```python
picks = [(r, c, "moving") for r, c in D.loc[~D["static"].astype(bool), ["row", "col"]].to_numpy()]
s = static.sample(min(args.static_per_image, len(static)), random_state=args.seed)
for r, c in sea_rc[rng.choice(len(sea_rc), args.sea_per_image, replace=False)]:
```
Three kinds of spots per image: every moving detection (ships with or without AIS, and their look-alikes); at most 10 fixed
objects, since the same turbines would otherwise fill the pool; 40 random open-sea pixels (`np.argwhere(sea)` lists the row and
column of every sea pixel, and `rng.choice(..., replace=False)` picks 40 different ones). Chips are 80×80, cut from the σ0
VV and VH images with the absolute normalisation, the same scale as the labelled chips.

## 41. `src/straitwatch/ssl.py`: SimCLR

```python
def sar_views(x, crop=64, max_db_shift=3.0, looks=4.0):
    i = torch.randint(0, s - crop + 1, (n,), device=x.device)
    rows = (i[:, None] + torch.arange(crop, device=x.device))[:, :, None]
    cols = (j[:, None] + torch.arange(crop, device=x.device))[:, None, :]
    v = x[torch.arange(n)[:, None, None, None], torch.arange(c)[None, :, None, None],
          rows[:, None], cols[:, None]]
```
A random 64×64 window from each 80×80 chip, done for the whole batch at once on the GPU with **advanced indexing**: four
index arrays (chip, layer, row, column) that broadcast to shape (n, c, 64, 64), each element saying which pixel to fetch.
`i[:, None] + arange(crop)` turns each start row into the 64 rows of its window.

```python
v = torch.rot90(v, k, dims=(2, 3))
v = v + (torch.rand(n, c, 1, 1) * 2 - 1) * max_db_shift / 10.0
speckle = gamma.sample(v.shape).clamp_min(1e-3)
return v + 10.0 * torch.log10(speckle) / 10.0
```
Then a rotation/mirror, a random brightness offset of up to ±3 dB per layer (the chips store dB / 10, hence `/ 10`), and new
**speckle**: radar intensity is multiplied by Gamma-distributed noise with mean 1 (math.md §3). With L = 4 "looks" its spread is
1/√4 = 50%. In dB, multiplying becomes adding `10·log10(noise)`. `clamp_min` avoids log(0).

```python
class SimCLR(nn.Module):
    def __init__(self, backbone, prepare, dim=128):
        self.head = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, dim))
    def forward(self, x):
        return F.normalize(self.head(self.backbone(self.prepare(x))), dim=1)
```
The ResNet backbone (512 numbers per chip) plus a small **projection head** to 128 numbers. `F.normalize` makes each vector length 1,
so a dot product between two of them is their cosine similarity. After pretraining only the backbone is kept: the head absorbs the
details specific to the matching game (math.md §33).

```python
def nt_xent(z1, z2, temperature=0.2):
    z = torch.cat([z1, z2])
    sim = z @ z.T / temperature
    sim.fill_diagonal_(float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
    return F.cross_entropy(sim, target)
```
- `z @ z.T` is the 2N × 2N table of similarities between every pair of views.
- The diagonal (a view with itself) is set to −∞ so it can never be chosen.
- Row i (view 1 of chip i) must pick column N + i (view 2 of the same chip), and vice versa: `target` lists those columns.
- `cross_entropy` then treats each row as a 2N−1-way classification (math.md §17, §33).

## 42. `scripts/pretrain_ssl.py`: the pretraining loop

```python
net = ResNetShip(pretrained=False)
model = SimCLR(net.backbone, net.prepare).to(device)
...
with torch.autocast("cuda", dtype=torch.float16):
    loss = nt_xent(model(sar_views(xb)), model(sar_views(xb)), args.temperature)
scaler.scale(loss).backward()
scaler.step(opt)
scaler.update()
```
- Starts from random weights (no ImageNet, no labels) and uses `ResNetShip.prepare` (VV, VH, VH − VV, enlarged to 128 px),
  so the backbone later drops straight into the classifier.
- Each batch: two independent views of the same 256 chips, the loss, one optimiser step.
- **Mixed precision**: `autocast` runs most layers in 16-bit floats, halving GPU memory; `GradScaler` multiplies the loss
  before `backward` so tiny gradients don't round to zero in 16 bits, then divides them back before the step.
  GPU peak: 2.3 GB of the 6 GB.
- `AdamW` is Adam with weight decay applied directly to the weights (the usual choice for pretraining).
- Only full batches are used (the loss needs many "wrong" partners per view).

At the end `model.backbone.state_dict()` (the backbone's weights only) is saved to `models/ssl_resnet18_backbone.pt`, and
`train.py --arch resnet18_ssl` loads it with `model.backbone.load_state_dict(...)` before fine-tuning exactly like the ImageNet run.

## 43. Metrics: `per_class_prf`, `scripts/class_report.py`, `scripts/detection_metrics.py`

```python
tp = np.array([np.sum((pred == c) & (y == c)) for c in classes], float)
called = np.array([np.sum(pred == c) for c in classes], float)
support = np.array([np.sum(y == c) for c in classes], float)
precision = np.divide(tp, called, out=np.zeros_like(tp), where=called > 0)
```
For each type c: `tp` = ships that are c and were called c, `called` = all ships called c, `support` = all ships that are c.
`np.divide(..., where=called > 0, out=zeros)` divides only where the denominator isn't 0 and leaves 0 elsewhere (a type never
predicted has precision 0, not a division error). Recall = tp / support, F1 = 2PR/(P+R) the same way. `scores_of` now returns
macro-F1 = mean of the four F1s, so every run, the bootstrap intervals and `paired_compare.py` include it automatically.

`scripts/class_report.py --name N --tags A B ...` reloads each run's `test_predictions.npz` (no retraining), computes the
summary with `summarise` and the per-class table seed by seed, and writes `outputs/runs/class_report_N.md/.json`.

```python
order = np.argsort(-scores)
tp = np.cumsum(is_tp[order]); fp = np.cumsum(~is_tp[order])
precision = tp / (tp + fp); recall = tp / n_true
ap = float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))
```
`detection_metrics.py`: sort detections from brightest to dimmest; `cumsum` counts, for each cut-off, how many kept detections are
paired with AIS (tp) or not (fp). `n_true` is the number of open-sea AIS ships, so recall can't reach 1 if some were never detected.
AP adds up precision × recall step (the area under the precision-recall curve). Truth: each image's AIS positions
(`labels/<scene>.csv`) looked up in the sea mask with `rasterio.transform.rowcol` (metres → pixel), keeping those on open sea inside
the image; `found` = the ship's MMSI appears among that image's detections.

## 44. Hold-out straits: `src/straitwatch/areas.py` and `--area`

`get_area(name)` returns where one strait's data lives: the training strait (`oresund`) keeps the old paths
(`data/processed/s1`, `labels`, `detections`, `detections_all.csv`, `chips`); a hold-out strait listed in `configs/dma_ais.toml`
under `[holdout.<name>]` gets the same layout under `data/processed/<name>/`, so its files can't mix into training.
`overlay_ais.py`, `detect_ships.py`, `build_sea_mask.py`, `calibrate_scenes.py`, `process_scenes.py` and `make_chips.py` take
`--area` (default `oresund`). `fetch_dma_ais.py` filters each day's zip once per area before deleting it.
`process_scenes.py --min-coverage 0.6` skips images that cover too little of a hold-out area. `train.py --holdout <chips.npz>`
scores every seed on the other strait's chips as well (never trained on), writing `holdout_predictions.npz` and `holdout_summary`.

## 45. The evaluation protocol in code: `configs/splits.toml`, `src/straitwatch/splits.py`, `scripts/split_report.py`

```python
VALIDATION = list(SPLITS["oresund"]["validation"])
SEALED_MONTHS = set(SPLITS["oresund"]["test_months"]) | set(SPLITS["great_belt"]["test_months"])

def is_sealed(dates):
    return np.isin(np.asarray(dates, dtype=str).astype("<U7"), sorted(SEALED_MONTHS))
```
`tomllib` reads the splits file once at import. `astype("<U7")` cuts each `YYYY-MM-DD` string to its first 7 characters
(`YYYY-MM`, the month), and `np.isin` checks it against the sealed months. `assert_not_sealed(dates, what)` stops the script
(`SystemExit`) with a clear message if any sealed date is present.

Where it acts:
- `make_chips.py` leaves sealed dates out of every chips file (`--sealed` cuts only them, for the final test).
- `make_unlabelled_chips.py` leaves them out of the self-supervised pool.
- `train.py` refuses a chips file (or `--holdout` file) containing them; `--val-dates` (old name `--test-dates`) defaults to the
  9 November validation dates; plots and printouts say "validation".
- `detection_metrics.py` and `dark_vessels.py` drop sealed images before scoring anything.
- `conformal_dates.CAL` now comes from the splits file.

`split_report.py` counts chips, dates and distinct vessels (`len(set(mmsi))`) per split; `np.isin(mmsi[val], mmsi[train])` marks
validation chips whose vessel also appears in training; `np.unique(..., return_counts=True)` twice gives "how many vessels have
1, 2, 3… validation chips".

## 46. Sealed images can't vote: `flag_static(reference=...)` and the sea mask

```python
tree = cKDTree(xy[ref])
neighbours = tree.query_ball_point(xy, r=radius)
n_scenes = np.array([len(set(ref_scenes[idx]) | {own}) for idx, own in zip(neighbours, scenes)])
```
The fixed-object filter counts in how many images a spot shows up. Now only the `reference` detections (not from sealed test
images) are put in the KD-tree, so they are the only "voters"; each detection counts the voter images near it plus its own image
(`| {own}`). A sealed image is judged against training and validation images only, and never changes their flags. Without
`reference` the result is identical to before (checked on all 2 349 old detections). `process_scenes.py` passes
`reference = not sealed`, and `build_sea_mask.py` leaves sealed images out of the median composite (audit §3: no transductive use
of test images).

`download_batch.sh` takes a 4th argument, the output folder (`data/raw/s1_slc` for the SLC pilot), so SLC products never land
among the GRD images that `process_scenes.py` reads.

## 47. Cluster bootstrap, all seeds saved, `scripts/evaluate_test.py`

```python
def cluster_draw(rng, groups):
    labels, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(labels))]
    pick = rng.integers(0, len(labels), len(labels))
    return np.concatenate([members[g] for g in pick])
```
`np.unique(..., return_inverse=True)` numbers the groups (dates) 0, 1, 2… and gives each ship its group number; `members[g]` lists
the ships of group g. A resample draws as many groups as there are, with replacement, and takes all ships of each. `summarise(...,
groups=dates)` uses it, so error bars account for ships of one date sharing the weather (audit §4).

`train.py` now saves every seed (`models/<tag>/seed<s>.pt`) and `models/<tag>/recipe.json` (architecture, layers, the training
mean/sd of the scalars, the chips file), everything needed to rebuild the model later.

`evaluate_test.py` is the only script allowed to read sealed chips. Before scoring it checks: `splits.toml` is frozen; `git merge-base
--is-ancestor protocol-v1 HEAD` (the code contains the protocol tag); no uncommitted changes in src/scripts/configs; the chips file
contains only sealed dates; the model was not already scored on that set (`outputs/test_access_log.jsonl`, unless `--force`, which is
itself logged). It predicts in batches of 256, scores all ships, new vessels (MMSI not in the model's training chips) and seen vessels
with a 10 000-draw cluster bootstrap over dates, and appends a log line with the commit and the SHA-256 of every weight file.

## 48. Plan v2 tooling: metric suite, manifests, tuning, report

- `evaluate.py`: `mcc`, `cohen_kappa`, `log_loss` (`np.clip` keeps ln away from 0), `brier` (`np.eye(K)[y]` builds one-hot rows),
  `ece` (bins of the top probability), `length_scores`, `full_scores` (all of them for one seed), `summarise_full` (seed mean, sd,
  per-seed values and a bootstrap that can resample dates), `mcnemar_exact` (`scipy.stats.binomtest`), `benjamini_hochberg`.
- `manifest.py`: `write_manifest` stores the git commit, whether `src/ scripts/ configs/` differ from it (and the diff itself),
  SHA-256 of the data files (read in 1 MB blocks so big files don't fill RAM) and of every config, the arguments and versions.
  `make_deterministic` seeds Python, NumPy and PyTorch and asks PyTorch for deterministic GPU kernels. `refuse_overwrite` stops a
  run whose tag already has results. `train.py` and `baseline_ladder.py` call all three (`--deterministic`, `--overwrite`).
- `baseline_ladder.py`: new `ladder_knn` rung (standardised features, k neighbours); `--params '{json}'` sets hyperparameters on
  the last step of each estimator (`get_params()` tells which names it accepts); `--drop-dates`; refuses sealed dates.
- `tune.py`: reads `configs/search_v2.toml`; `sample` draws one value per hyperparameter (log-uniform: uniform in ln); all 12 trials
  are drawn up front, so an interrupted search resumes with the same trials; each trial runs the family's script on 3 date folds
  (`--val-dates` = the fold, `--drop-dates` = validation + calibration), averages macro-F1, logs a line in
  `outputs/tuning/<family>.jsonl`, and deletes the fold runs.
- `report_v2.py`: every score for all / new / seen vessels, per class, and the paired comparisons (same resampled dates for both
  models), with McNemar and the BH decision, into `outputs/runs/report_<name>.md/.json`.

## 49. Reading SLC images: `src/straitwatch/slc.py`, `scripts/slc_chips.py`

- `open_subswaths(zip, pol)` reads, for each of the 3 sub-swaths, the annotation XML (bursts with their start time and valid
  samples per line, the ~200-point geolocation grid, line interval, range sampling rate), the calibration XML (sigmaNought A per
  range pixel, averaged over azimuth) and the name of the measurement TIFF. The TIFF is stored uncompressed inside the zip, so
  `rasterio` reads any window straight from `/vsizip/...` in milliseconds.
- `_tag` finds `<tag ...>text</tag>`; the `(?: [^>]*)?` part allows attributes like `count="1519"`.
- `LinearNDInterpolator(lonlat, [azimuth time, slant-range time])` triangulates the grid points and interpolates linearly inside each
  triangle: (lon, lat) → times. Times are seconds since 2000 (`_t`); float64 keeps ~0.1 µs precision, far below the 2 ms line interval.
- `locate`: sample = (slant-range time − time of sample 0) × sampling rate; for each burst, line = (azimuth time − burst start) / line
  interval; valid only inside the burst's valid samples; among overlapping bursts, the largest distance to a burst edge wins.
- `read` uses `boundless=True` (zeros outside the image) and divides the complex numbers by A, so |c|² = σ0 and the phase is kept.
- `recentre` smooths the power with a 3 × 9 box (lines are ~14 m, samples ~2.3 m, so 9 samples ≈ 3 lines in metres) and moves to the
  brightest spot near the centre: the grid interpolation is good to ~10 samples, the ship is then centred exactly.
- `slc_chips.py` cuts a 128 × 512 complex window (VV, VH) for every AIS-paired moving ship of the GRD image of the same date (same ships
  as the GRD chips; keys `grd_scene/row/col` join them), skips windows that are > 20% outside valid burst data, saves them, re-opens
  the file to check it (count, finite, non-zero) and only then deletes the SLC zip (approved for the 10 pilot images), logging each
  deletion in `logs/slc_deletions.jsonl`.

![SLC vs GRD](figures/slc_vs_grd_examples.png)

**Figure.** Four of the longest ships of 2026-08-03. Top: SLC VV intensity (dB, −25 to +10), lines = azimuth (~14 m), columns = slant
range (~2.3 m, ~3.7 m on the ground), stretched so metres are square; the image is mirrored relative to GRD (radar geometry, not
north-up). Bottom: the same ships in GRD VV σ0 (10 m pixels, north up). Wakes and the hull outline are sharper in SLC.

## 50. `predict` in batches (scripts/train.py)

`predict` now runs the model over 256 chips at a time and joins the results. The model is in eval mode (batch norm uses its stored
statistics, dropout is off), so every chip's output is the same as before; only the GPU memory changes. Scoring all 1,588 v2
training chips in one pass with a ResNet-18 asked for 1.55 GB more than the 6 GB card had. `run_plan_v2.sh` gained
`RESUME_NETS=1`, which skips the ladder and CNN final runs (already done) and restarts at the ResNet runs.

## 51. Ablation switches and `scripts/run_ablations_v2.sh` (plan v2 §7)

- `train.py --label-smoothing 0.1`: `CrossEntropyLoss(label_smoothing=ε)` trains towards (1 − ε) on the true class and ε/K on every
  class, so one wrong label pulls less hard (see math.md §38). `--no-length-head` sets the length-loss weight to 0, so only the class
  head shapes the shared layers. Both are recorded in the manifest.
- `make_chips.py --keep-static` treats every detection as moving (fixed-object filter off); `--detections` reads another
  detections table.
- `detect_ships.py --variant _radius` and `process_scenes.py --variant _radius` write `detections_radius/` and
  `detections_all_radius.csv`: the radius-matcher labels for the matcher ablation, without touching the main files.
- `run_ablations_v2.sh` runs, one change at a time from the final self-supervised ResNet with its tuned settings: median
  normalisation, VV only, no augmentation, no class weights, no length head, label smoothing (5 seeds); chip size 48 and 96 px,
  fixed-object filter off, radius matcher (3 seeds); learning curve at 25% and 50% of the training dates × 3 date subsets for the
  ResNet and the forest (100% = the final runs). A run is skipped if its `metrics.json` exists, so the script can be restarted.

## 52. `scripts/calibration_v2.py`: temperature scaling

- `scale(p, T)`: log-probabilities divided by T, then softmax again (subtracting the row maximum first keeps `exp` from overflowing).
  Dividing every logit by the same T keeps their order, so the predicted class never changes.
- `fit_T`: `minimize_scalar` over log T in [−3, 3] (T between 0.05 and 20, always positive) minimising the log-loss on the
  calibration dates, once per seed. The validation dates are only used to measure the result.
- `prior_correct` divides by the class weights (math.md §37) and renormalises; T is refitted after it.
- `reliability`: ships are binned by confidence (probability of the predicted class); each dot is a bin's mean confidence vs its
  accuracy; bins with fewer than 3 ships are left out.

![Reliability](figures/reliability_v2.png)

**Figure.** Reliability diagrams on the 196 validation ships. x: confidence (mean probability of the predicted class in the bin);
y: share of ships in the bin whose prediction is right; dashed line: perfect calibration. Left: the self-supervised ResNet, seed 0,
before and after temperature scaling. Right: every model after scaling. With ~20 ships per bin, each dot moves by about ±0.1 by
chance alone.

## 53. `scripts/label_noise.py`

- `inconsistent`: groupby MMSI; more than one class, or (max − min) / median length > 0.2, across dates.
- `near_gate`: the 5% of pairings with the largest `match_d2`, the matcher's squared normalised distance (math.md §20).
- `cl_flag`: `GroupKFold(5)` by date, so a ship's probabilities come from a forest that never saw that date. The per-class threshold
  t_k is the mean probability the forest gives class k on chips labelled k; a chip labelled y is flagged when p_y < t_y and some
  other class k has p_k ≥ t_k (math.md §39). `cl_suggested` is the most probable such class.
- The audit sheet mixes 100 random chips (for an unbiased error rate) with up to 100 flagged ones, at most 25 per class first,
  shuffled so the checker cannot tell which is which.

## 54. `scripts/detector_sweep.py`

- Re-runs detection on the 9 validation images for k = 8, 10, 14, 16 into `detections_k<k>/` (k = 12 is the main run).
- Fixed objects: `cKDTree.query(..., distance_upper_bound=60)` returns the nearest main-run fixed spot within 60 m (∞ otherwise).
- `distance_transform_edt(sea)` gives, for every sea pixel, the distance in pixels to the nearest land pixel; × 10 m.
- False alarms per 1 000 km²: detections without AIS / covered sea area summed over the 9 images × 1 000.
- End to end: each open-sea AIS ship gets the seed-averaged "right class" and "length within 20%" of its chip, or 0 if it was not
  detected or has no chip.

**Fix (same day).** The first version zipped the full scene column with the MMSI column after `dropna()`, which misaligned them
and halved the recall. It now drops unpaired rows from the whole table first. Check: at k = 12 it gives exactly the
`detection_metrics.py` numbers for the validation dates (P 63.3%, R 85.0%).

![Detector sweep](figures/detector_sweep_v2.png)

**Figure.** CFAR threshold sweep on the 9 validation images. x: recall (share of open-sea AIS ships detected); y: precision (share
of non-fixed detections paired with AIS; a lower bound, since ships without AIS count as false alarms). Each dot is one k from 8 to 16.
Raising k removes false alarms (12.7 → 2.9 per 1 000 km²) and loses few AIS ships (86.7% → 81.5%).

## 55. `scripts/ablation_summary_v2.py`

- Pipeline ablations change which ships are in the validation set (a 96 px window falls off the image more often, the radius
  matcher pairs differently). The final model and each ablation are therefore compared on the ships both contain, matched by
  (date, MMSI), and only where both give the ship the same label. Seeds 0–2 of the final model are used against the 3-seed ablation.
  The difference is bootstrapped by whole dates (`cluster_draw`).
- Learning curve: `curve_fit` of a − b·n^(−c) (bounds keep a ≤ 1 and c > 0) through 3 points (25%, 50%, 100% of the training dates).
  Three points fit three parameters exactly, so the extrapolation to 2× the data is a rough guide, not a forecast. The bars at 25% and
  50% are the spread over 3 date subsets; at 100% there is one subset, so the bar is the spread over seeds.

![Learning curve](figures/learning_curve_v2.png)

**Figure.** Learning curve. x: number of training ships (25%, 50% and 100% of the training dates); y: macro-F1 on the 196 validation
ships (mean over seeds and date subsets; bars: min–max over subsets, over seeds at 100%). Blue: self-supervised ResNet; orange:
random forest; dashed: power-law fits. The ResNet is still rising at the right edge; the forest is almost flat.

## 56. `scripts/slc_compare_cnn.py`: the ResNet arm of the SLC pilot

- `slc_to_grid`: power averaged over 2 range samples, then `ndimage.zoom` (bilinear) by (azimuth spacing / 5 m, ground-range
  spacing / 5 m) so a pixel is 5 m × 5 m on the ground; the central 128 × 128 pixels cover the same 640 m as a 64 px GRD chip.
  Zooming linear power (not dB) keeps the mean brightness right. The same `(dB − sea reference) / 10` scaling as training follows.
- `run`: for each date, a fresh ResNet from the self-supervised backbone is fine-tuned on the other 9 dates with the final model's
  tuned settings (two learning rates, cosine schedule, class weights, rotations and mirrors) and predicts the held-out date.
  `make_deterministic(seed)` before each fold makes reruns identical.
- The decision rule and bootstrap are the same as in `slc_compare.py` (section 49).
