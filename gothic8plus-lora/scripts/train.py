"""Stage a versioned train-only dataset and run or resume the pinned mflux trainer."""

import argparse
import math
import resource
import shutil
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from common import MODEL, ROOT, digest, offline, read, snapshot, write


def prepare(mode, run):
    cfg = read(ROOT / f"configs/{mode}.json")
    data = run / "data"
    data.mkdir()
    rows = [r for r in read(ROOT / "dataset/manifest.json") if r["split"] == "train"]
    if mode == "smoke":
        rows = [r for r in rows if r["id"] in ("p01", "p02", "p13", "p24")]
        if len(rows) != 4:
            raise ValueError("Smoke examples missing")
    index = {}
    for row in rows:
        for field, checksum, ext in [("file", "sha256", "png"), ("caption", "caption_sha256", "txt")]:
            src = ROOT / row[field]
            name = row["id"] + "." + ext
            if digest(src) != row[checksum]:
                raise ValueError(f"Dataset checksum changed: {src}")
            shutil.copyfile(src, data / name)
            index[name] = row[checksum]
    (data / "preview.txt").write_text(read(ROOT / "evaluation/prompts/fixed.json")[0]["prompt"])
    index["preview.txt"] = digest(data / "preview.txt")
    write(run / "data-index.json", index)
    cfg.update(model_path=str(snapshot()), data=str(data))
    cfg["checkpoint"]["output_path"] = str(run / "results")
    write(run / "config.json", cfg)


class Paused(Exception):
    pass


def execute(run, resume, stop_after):
    offline()
    import mlx.core as mx
    from mflux.models.common.training import trainer
    from mflux.models.common.training.runner import TrainingRunner
    from mflux.models.common.training.state.training_state import TrainingState
    from mflux.models.flux2.training_adapter.flux2_training_adapter import Flux2TrainingAdapter

    data = run / "data"
    if read(run / "data-index.json") != {p.name: digest(p) for p in data.iterdir()}:
        raise ValueError("Staged data or captions changed")
    if resume and resume.resolve().parent != run / "results/checkpoints":
        raise ValueError("Select a checkpoint from this run")
    cfg = read(run / "config.json")
    if cfg["model"] != MODEL or Path(cfg["model_path"]) != snapshot():
        raise ValueError("Base snapshot mismatch")
    total_steps = (
        math.ceil((len(list(data.glob("*.png")))) / cfg["training_loop"]["batch_size"])
        * cfg["training_loop"]["num_epochs"]
    )
    if stop_after is not None and (
        stop_after < 1 or stop_after > total_steps or stop_after % cfg["checkpoint"]["save_frequency"]
    ):
        raise ValueError("--stop-after must select a scheduled checkpoint in this run")
    if resume and resume.resolve() != max(resume.resolve().parent.glob("*_checkpoint.zip")):
        raise ValueError("Use the latest checkpoint to avoid overwriting later updates")
    norms = []
    updates = []
    encoded = []
    started = time.perf_counter()
    save = TrainingState.save
    clip = trainer.clip_grad_norm
    encode = Flux2TrainingAdapter.encode_data

    def checkpoint(state, adapter, spec):
        # mflux writes its ZIP in place, including a second save at the final
        # iteration. Publish a closed archive atomically on the same filesystem.
        # A sibling directory preserves the relative data-root depth in run.json.
        output = Path(spec.checkpoint.output_path)
        name = f"{state.iterator.num_iterations:07d}_checkpoint.zip"
        with TemporaryDirectory(dir=output.parent) as temp:
            staged_spec = replace(spec, checkpoint=replace(spec.checkpoint, output_path=temp))
            save(state, adapter, staged_spec)
            destination = output / "checkpoints" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            (Path(temp) / "checkpoints" / name).replace(destination)
        if state.iterator.num_iterations == stop_after:
            raise Paused()

    def checked_clip(grads, limit):
        clipped, norm = clip(grads, limit)
        value = float(norm)
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite gradient")
        norms.append(value)
        updates.append(time.perf_counter() - started)
        return clipped, norm

    def measure_encode(self, **kwargs):
        before = time.perf_counter()
        result = encode(self, **kwargs)
        encoded.append(time.perf_counter() - before)
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(TrainingState, "save", checkpoint))
        stack.enter_context(patch.object(trainer, "clip_grad_norm", checked_clip))
        stack.enter_context(patch.object(Flux2TrainingAdapter, "encode_data", measure_encode))
        try:
            TrainingRunner.train(
                config_path=None if resume else str(run / "config.json"),
                resume_path=str(resume) if resume else None,
            )
        except Paused:
            print(f"Paused after durable checkpoint {stop_after}")
    write(
        run / ("resume-metrics.json" if resume else "metrics.json"),
        dict(
            wall_s=time.perf_counter() - started,
            encoder_s=encoded,
            grad_norm=norms,
            update_at_s=updates,
            peak_mlx_bytes=mx.get_peak_memory(),
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["pilot", "smoke"])
    p.add_argument("run", help="new run directory name under training/checkpoints")
    p.add_argument("--resume", type=Path)
    p.add_argument("--stop-after", type=int, help="pause after this scheduled checkpoint")
    a = p.parse_args()
    if Path(a.run).name != a.run or a.run in ("", ".", ".."):
        p.error("run must be a single directory name")
    run = ROOT / "training/checkpoints" / a.run
    if not a.resume:
        run.mkdir(parents=True, exist_ok=False)
        prepare(a.mode, run)
    execute(run, a.resume, a.stop_after)
