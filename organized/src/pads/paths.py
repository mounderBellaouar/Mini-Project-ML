import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # .../organized
DATA = ROOT / "data"
WORK = ROOT / "work"
RESULTS = WORK / "combined" / "results"
DEPLOY = ROOT / "deployment"

# Raw PADS data (only needed to rebuild the log spectrum or read raw recordings).
# Order: $PADS_RAW_DIR, the repo root (movement/ next to organized/), the PhysioNet download in ~/Downloads.
_PADS = "pads-parkinsons-disease-smartwatch-dataset-1.0.0"
_CANDIDATES = [ROOT.parent, Path.home() / "Downloads" / _PADS / _PADS]
RAW_DIR = Path(os.environ["PADS_RAW_DIR"]) if os.environ.get("PADS_RAW_DIR") else next(
    (p for p in _CANDIDATES if (p / "movement" / "timeseries").is_dir()), _CANDIDATES[0])
TS_DIR = RAW_DIR / "movement" / "timeseries"


def results_dir(name: str) -> Path:
    """work/combined/results/<name>/ (created if missing)."""
    p = RESULTS / name
    p.mkdir(parents=True, exist_ok=True)
    return p
