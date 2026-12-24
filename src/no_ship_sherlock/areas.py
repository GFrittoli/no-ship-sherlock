"""Where each strait's data lives.

The training strait (Øresund) keeps the original paths under data/processed/.
A hold-out strait (configs/dma_ais.toml [holdout.<name>]) gets its own folder
data/processed/<name>/ with the same layout, so nothing of it can mix into training:

    s1/            cropped images (<scene>_vv_db.tif, <scene>_{vv,vh}_s0.tif, sea_mask.tif)
    labels/        AIS positions at image time, one csv per image
    detections/    detections paired with AIS, one csv per image
    detections_all.csv
    chips/
"""

from dataclasses import dataclass
from pathlib import Path

from no_ship_sherlock.dma_ais import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAINING_AREA = "oresund"


@dataclass(frozen=True)
class Area:
    name: str
    aoi: dict          # lat_min, lat_max, lon_min, lon_max (degrees)
    ais_dir: Path      # filtered daily AIS parquet files
    root: Path         # data/processed or data/processed/<name>

    @property
    def suffix(self) -> str:
        """'' for the training strait, '_<name>' otherwise (for output file names)."""
        return "" if self.name == TRAINING_AREA else f"_{self.name}"

    @property
    def s1(self) -> Path:
        return self.root / "s1"

    @property
    def labels(self) -> Path:
        return self.root / "labels"

    @property
    def detections(self) -> Path:
        return self.root / "detections"

    @property
    def detections_all(self) -> Path:
        return self.root / "detections_all.csv"

    @property
    def chips(self) -> Path:
        return self.root / "chips"


def area_names(config: str | Path = PROJECT_ROOT / "configs/dma_ais.toml") -> list[str]:
    return [TRAINING_AREA, *load_config(config).get("holdout", {})]


def get_area(name: str = TRAINING_AREA,
             config: str | Path = PROJECT_ROOT / "configs/dma_ais.toml") -> Area:
    cfg = load_config(config)
    if name == TRAINING_AREA:
        return Area(name, cfg["aoi"], PROJECT_ROOT / cfg["output"]["processed_dir"],
                    PROJECT_ROOT / "data/processed")
    h = cfg["holdout"][name]
    aoi = {k: h[k] for k in ("lat_min", "lat_max", "lon_min", "lon_max")}
    return Area(name, aoi, PROJECT_ROOT / h["processed_dir"], PROJECT_ROOT / "data/processed" / name)
