"""Run manifests and determinism (docs/experiment-plan-v2.md §4, audit §8.4-8.5).

write_manifest(out_dir, args, data_files) records which code, data and environment
produced a run: git commit and whether the tree was dirty (with the diff), SHA-256 of
the data and config files, the arguments, library / CUDA / GPU versions and the time.
"""

import datetime as dt
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _git(*a) -> str:
    return subprocess.run(["git", *a], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(out_dir: Path, args, data_files=()) -> dict:
    import sklearn
    import torch
    diff = _git("diff", "HEAD", "--", "src", "scripts", "configs")
    m = {"time_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
         "command": [sys.executable, *sys.argv],
         "args": vars(args),
         "git_commit": _git("rev-parse", "HEAD").strip(),
         "git_dirty": bool(diff),
         "git_diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
         "data_sha256": {str(Path(f).relative_to(PROJECT_ROOT)): sha256(Path(f)) for f in data_files},
         "configs_sha256": {p.name: sha256(p) for p in sorted((PROJECT_ROOT / "configs").glob("*.toml"))},
         "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
         "sklearn": sklearn.__version__, "cuda": torch.version.cuda,
         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
         "host": platform.node()}
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(m, open(out_dir / "manifest.json", "w"), indent=1, default=str)
    if diff:
        (out_dir / "uncommitted.diff").write_text(diff)
    return m


def make_deterministic(seed: int) -> None:
    """Same numbers on every rerun on this machine (slower GPU kernels)."""
    import torch
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def refuse_overwrite(out_dir: Path, overwrite: bool) -> None:
    if out_dir.exists() and (out_dir / "metrics.json").exists() and not overwrite:
        raise SystemExit(f"{out_dir} already exists: runs are never overwritten (use a new --tag, "
                         "or --overwrite for a scratch run)")
