"""Verify loss, adapter updates and optimizer progress, then extract native inference weights."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

from common import MODEL, REPO, REV, digest, read, write


def checkpoint(path):
    from safetensors.torch import load

    with ZipFile(path) as z:
        files = json.loads(z.read("checkpoint.json"))["files"]
        blob = z.read(files["lora_adapter"])
        cfg = json.loads(z.read(files["config"]))
        itr = json.loads(z.read(files["iterator"]))
        losses = json.loads(z.read(files["loss"]))["step_loss"]
        step = itr["num_iterations"]
        state = load(z.read(files["optimizer"]))
        accum = cfg["optimizer"].get("gradient_accumulation_steps", 1)
        if int(state["step"]) != step // accum:
            raise ValueError("Optimizer and iterator progress differ")
        return blob, load(blob), cfg, step, losses


def export(run, step, dest):
    folder = run / "results/checkpoints"
    _, initial, _, _, _ = checkpoint(folder / "0000000_checkpoint.zip")
    path = folder / f"{step:07}_checkpoint.zip"
    blob, final, cfg, iteration, losses = checkpoint(path)
    targets = {
        f"transformer.{target['module_path'].format(block=b)}.lora_{matrix}.weight"
        for target in cfg["lora_layers"]["targets"]
        for b in range(target["blocks"]["start"], target["blocks"]["end"])
        for matrix in "AB"
    }
    if (
        cfg["model"] != MODEL
        or Path(cfg["model_path"]).name != REV
        or step <= 0
        or iteration != step
        or set(final) != targets
        or set(initial) != targets
        or [x["step"] for x in losses] != list(range(1, step + 1))
        or not all(math.isfinite(x["loss"]) for x in losses)
    ):
        raise ValueError("Base, targets, recorded loss or step mismatch")
    delta = {key: float((val.float() - initial[key].float()).norm()) for key, val in final.items()}
    if not all(math.isfinite(v) and v > 0 for v in delta.values()):
        raise ValueError("Expected every adapter matrix to change and remain finite")
    checksum = hashlib.sha256(blob).hexdigest()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and digest(dest) != checksum:
        raise FileExistsError(dest)
    if not dest.exists():
        with dest.open("xb") as out:
            out.write(blob)
    report = dict(
        model=MODEL,
        repo=REPO,
        revision=REV,
        trigger="gothic8plus",
        step=step,
        sha256=checksum,
        checkpoint_sha256=digest(path),
        bytes=len(blob),
        checkpoint_bytes=path.stat().st_size,
        losses=losses,
        delta_l2=delta,
        dataset_index=read(run / "data-index.json"),
    )
    write(dest.with_suffix(".json"), report)
    print(f"{dest}: {checksum}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("step", type=int)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    export(a.run, a.step, a.dest)
