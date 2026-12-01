"""Compare saved checkpoints on two fixed prompts for visual selection."""

import argparse
from pathlib import Path

from common import ROOT, read
from export import export
from render import render
from review import sheet


def shortlist(run, steps):
    prompts = [r for r in read(ROOT / "evaluation/prompts/fixed.json") if r["id"] in ("e01", "e06")]
    arms = [("Base", ROOT / "evaluation/baseline")]
    for step in steps:
        folder = ROOT / "evaluation/checkpoints" / run.name / str(step)
        adapter = folder / "adapter.safetensors"
        export(run, step, adapter)
        render(prompts, folder, adapter)
        arms.append((f"Step {step}", folder))
    items = [
        (label + " " + row["id"], folder / (row["id"] + "_0.png"))
        for row in prompts
        for label, folder in arms
    ]
    sheet(items, ROOT / "evaluation/comparisons" / f"{run.name}-selection.png", len(arms), 190, 184)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("steps", type=int, nargs="+")
    a = p.parse_args()
    shortlist(a.run, a.steps)
