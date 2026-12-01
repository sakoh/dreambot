import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "flux2-klein-4b"
REPO = "mflux-community/flux2-klein-4b-mflux-q4"
REV = "794cd159538149ad9830848508c31f0ea7088e58"


def offline():
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        MPLCONFIGDIR=str(ROOT / ".runtime/matplotlib"),
        DREAMBOT_MAX_MODELS="1",
    )


def snapshot():
    from dreambot.engine.weights import hf_cache_dir, snapshot_is_complete

    path = hf_cache_dir() / ("models--" + REPO.replace("/", "--")) / "snapshots" / REV
    if not snapshot_is_complete(path):
        raise FileNotFoundError(f"Install the pinned local snapshot: {path}")
    return path


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
