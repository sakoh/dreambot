"""Render reserved subjects once per arm and compare with the withheld reference."""

import argparse

import numpy as np
from common import ROOT, read, write
from compare import thumbnail
from render import render
from review import sheet

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    from pathlib import Path

    p.add_argument("adapter", type=Path)
    args = p.parse_args()
    records = [r for r in read(ROOT / "dataset/manifest.json") if r["split"] == "validation"]
    prompts = [
        dict(
            id=r["id"],
            seed=110000 + int(r["id"][1:]),
            prompt=(ROOT / r["caption"]).read_text().strip(),
            width=r["recipe"]["width"],
            height=r["recipe"]["height"],
        )
        for r in records
    ]
    arms = [("base", None), ("full", args.adapter)]
    for label, adapter in arms:
        render(prompts, ROOT / f"evaluation/checkpoints/heldout/{label}", adapter)
    items = []
    metrics = {}
    for r in records:
        name = r["id"]
        ref = ROOT / r["file"]
        items.append((name + "   withheld", ref))
        metrics[name] = {}
        for label, _ in arms:
            path = ROOT / f"evaluation/checkpoints/heldout/{label}/{name}_0.png"
            items.append((name + "   " + label, path))
            metrics[name][label] = float(np.abs(thumbnail(ref) - thumbnail(path)).mean())
    dest = ROOT / "evaluation/comparisons"
    sheet(items, dest / "heldout.png", 3, 185, 170)
    write(dest / "heldout-thumbnail-mae.json", metrics)
