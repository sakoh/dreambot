"""Render candidates or a fixed comparison arm through Dreambot's real MLX backend."""

import argparse
import threading
import time
from pathlib import Path

from common import MODEL, REPO, REV, ROOT, digest, offline, read, snapshot, write


def render(rows, directory, adapter=None, strength=1.0):
    offline()
    import mlx.core as mx

    from dreambot.engine.backends.base import JobContext
    from dreambot.engine.backends.mlx_backend import MlxBackend
    from dreambot.engine.protocol import GenerateRequest, Lora

    backend = MlxBackend()
    weights = snapshot()
    for row in rows:
        name = row["id"]
        img = directory / f"{name}_0.png"
        sidecar = directory / f"{name}.json"
        recipe = dict(
            row,
            model=MODEL,
            repo=REPO,
            revision=REV,
            steps=4,
            guidance=1.0,
            adapter_sha256=digest(adapter) if adapter else None,
            strength=strength,
        )
        if img.exists() and sidecar.exists():
            saved = read(sidecar)
            if saved["recipe"] != recipe or saved["sha256"] != digest(img):
                raise ValueError(f"Existing render differs from recipe or checksum: {img}")
            continue
        req = GenerateRequest(
            id=name,
            model=MODEL,
            prompt=row["prompt"],
            seeds=[row["seed"]],
            width=row["width"],
            height=row["height"],
            steps=4,
            guidance=1.0,
            loras=[Lora(path=str(adapter.resolve()), scale=strength)] if adapter else [],
            weights=str(weights),
            out_dir=str(directory),
            basename=name,
        )
        started = time.monotonic()
        events = []
        backend.generate(req, JobContext(name, events.append, threading.Event()))
        write(
            sidecar,
            dict(
                recipe=recipe,
                sha256=digest(img),
                versions=backend.versions(),
                wall_seconds=time.monotonic() - started,
                peak_mlx_bytes=mx.get_peak_memory(),
                events=[e.model_dump() for e in events if e.type in ("image", "loaded")],
            ),
        )
        print(img, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=["candidates", "baseline", "full", "half", "zero"])
    p.add_argument("--adapter", type=Path)
    p.add_argument("--trial", choices=["pilot", "smoke"], default="pilot")
    p.add_argument("--only", help="single prompt ID")
    args = p.parse_args()
    if bool(args.adapter) != (args.arm in ("full", "half", "zero")):
        p.error("--adapter is required for full, half and zero")
    candidates = args.arm == "candidates"
    source = "configs/candidates.json" if candidates else "evaluation/prompts/fixed.json"
    folder = {
        "candidates": "dataset/raw",
        "baseline": "evaluation/baseline",
        **{k: f"evaluation/checkpoints/{args.trial}/{k}" for k in ("full", "half", "zero")},
    }[args.arm]
    rows = read(ROOT / source)
    if args.only:
        rows = [r for r in rows if r["id"] == args.only]
        if not rows:
            p.error("unknown prompt ID")
    render(rows, ROOT / folder, args.adapter, {"half": 0.5, "zero": 0.0}.get(args.arm, 1.0))
