import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = Path(os.environ.get("FTG_MODELS", ROOT / "checkpoints")).resolve()
CAPTIONS = Path(os.environ.get("FTG_CAPTIONS", ROOT / "outputs" / "captioning")).resolve()


def stage(name):
    folder = CAPTIONS / name
    folder.mkdir(exist_ok=True, parents=True)
    return folder
