"""Verify the recorded pilot against local artifacts and summarize measured performance."""

import argparse
import statistics
from importlib.metadata import version
from pathlib import Path

import numpy as np
from common import MODEL, REPO, REV, ROOT, digest, read, write
from export import checkpoint
from PIL import Image
from pixels import PALETTE


def audit(smoke, continuous, pilot, adapter):
    from dreambot.engine.registry import REGISTRY
    from dreambot.engine.weights import installed

    manifest = ROOT / "dataset/manifest.json"
    rows = read(manifest)
    reference_colors = set(map(tuple, PALETTE))
    train_hashes = {}
    for row in rows:
        src = ROOT / row["file"]
        cap = ROOT / row["caption"]
        raw = ROOT / f"dataset/raw/{row['id']}_0.png"
        if (
            digest(src) != row["sha256"]
            or digest(cap) != row["caption_sha256"]
            or digest(raw) != row["raw_sha256"]
            or not cap.read_text().startswith("gothic8plus, ")
        ):
            raise ValueError(f"Reference provenance mismatch: {src}")
        a = np.array(Image.open(src).convert("RGB"))
        logical = a[::4, ::4]
        if (
            not np.array_equal(a, logical.repeat(4, 0).repeat(4, 1))
            or set(map(tuple, np.unique(logical.reshape(-1, 3), axis=0))) - reference_colors
        ):
            raise ValueError(f"Reference grid/palette violation: {src}")
        if row["split"] == "train":
            train_hashes[row["id"] + ".png"] = row["sha256"]
            train_hashes[row["id"] + ".txt"] = row["caption_sha256"]
    staged = read(pilot / "data-index.json")
    if train_hashes != {k: v for k, v in staged.items() if k != "preview.txt"}:
        raise ValueError("Pilot data differs from reviewed training split")
    end = "results/checkpoints/0000008_checkpoint.zip"
    restored = checkpoint(smoke / end)
    control = checkpoint(continuous / end)
    delta = max(float((v - control[1][k]).abs().max()) for k, v in restored[1].items())
    if delta or [x["loss"] for x in restored[-1]] != [x["loss"] for x in control[-1]]:
        raise ValueError("Uninterrupted and resumed smoke runs differ")
    meta = read(pilot / "metrics.json")
    norms = meta["grad_norm"]
    all_losses = checkpoint(max((pilot / "results/checkpoints").glob("*_checkpoint.zip")))[-1]
    if len(norms) != len(all_losses) or not np.isfinite(norms).all() or min(norms) <= 0:
        raise ValueError("Missing or invalid pilot gradients")
    adapter_meta = read(adapter.with_suffix(".json"))
    if digest(adapter) != adapter_meta["sha256"] or adapter_meta["dataset_index"] != staged:
        raise ValueError("Unexpected export or staged dataset")
    base = ROOT / "evaluation/baseline"
    ckpt = ROOT / "evaluation/checkpoints/pilot"
    check = np.array(Image.open(base / "e01_0.png")).astype(float)
    differences = {}
    for arm in ["zero", "half", "full"]:
        image = ckpt / arm / "e01_0.png"
        if read(ckpt / arm / "e01.json")["recipe"]["adapter_sha256"] != digest(adapter):
            raise ValueError("Compared export differs")
        differences[arm] = float(np.abs(check - np.array(Image.open(image))).mean())
    if not differences["zero"] < differences["half"] < differences["full"]:
        raise ValueError("Strength response failed on e01")
    times = meta["update_at_s"]
    warm = statistics.median(np.diff(times))
    raw = [read(p) for p in (ROOT / "dataset/raw").glob("*.json")]
    return dict(
        model=MODEL,
        repo=REPO,
        revision=REV,
        adapter_sha256=digest(adapter),
        dataset_version=digest(manifest),
        uv_lock_sha256=digest(ROOT.parent / "uv.lock"),
        packages={
            k: version(k)
            for k in (
                "dreambot",
                "mflux",
                "mlx",
                "mlx-metal",
                "mlx-vlm",
                "pillow",
                "numpy",
                "safetensors",
                "torch",
            )
        },
        cached_models={
            spec.id: [dict(repo=w.repo, revision=w.path.name, quant=w.label) for w in found]
            for spec in REGISTRY
            if (found := installed(spec))
        },
        smoke_resume_max_abs_tensor_difference=delta,
        smoke_losses=[x["loss"] for x in restored[-1]],
        selected_step=adapter_meta["step"],
        adapter_bytes=adapter.stat().st_size,
        checkpoint_bytes=adapter_meta["checkpoint_bytes"],
        control_mae_8bit=differences,
        training_images=len(train_hashes) // 2,
        validation_images=sum(r["split"] == "validation" for r in rows),
        candidate_count=len(raw),
        total_updates=len(norms),
        loss_range=[min(i["loss"] for i in all_losses), max(i["loss"] for i in all_losses)],
        grad_norm_range=[min(norms), max(norms)],
        dataset_encode_s=sum(meta["encoder_s"]),
        run_wall_s=meta["wall_s"],
        median_update_interval_s=warm,
        peak_mlx_bytes=meta["peak_mlx_bytes"],
        peak_rss_bytes=meta["peak_rss_bytes"],
        candidate_median_wall_s=statistics.median(r["wall_seconds"] for r in raw),
        candidate_peak_mlx_bytes=max(r["peak_mlx_bytes"] for r in raw),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("smoke", "continuous", "pilot", "adapter", "report"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    write(a.report, audit(a.smoke, a.continuous, a.pilot, a.adapter))
