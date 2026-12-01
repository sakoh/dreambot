"""Compare untouched model outputs, including simple memorization and grid diagnostics."""

import argparse
import textwrap

import numpy as np
from common import ROOT, digest, read, write
from PIL import Image, ImageDraw, ImageFont
from pixels import PALETTE


def thumbnail(path, size=32):
    return np.array(Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BOX), dtype=float)


def metrics(path, refs):
    image = Image.open(path).convert("RGB")
    a = np.array(image)
    colors, counts = np.unique(a.reshape(-1, 3), axis=0, return_counts=True)
    master = set(map(tuple, PALETTE))
    match = sum(int(n) for c, n in zip(colors, counts, strict=True) if tuple(c) in master)
    # Exact constancy of aligned 4x4 display pixels. Compare before quantization.
    h, w, _ = a.shape
    blocks = a.reshape(h // 4, 4, w // 4, 4, 3)
    flat = np.all(blocks == blocks[:, :1, :, :1, :], axis=(1, 3, 4)).mean()
    thumb = thumbnail(path)
    distances = [(float(np.abs(thumb - r).mean()), name) for name, r in refs]
    dist, name = min(distances)
    return dict(
        colors=len(colors),
        master_fraction=match / (w * h),
        uniform_4x4=float(flat),
        closest_train=name,
        thumbnail_mae=dist,
    )


def compare(trial, names, arms):
    manifest = read(ROOT / "dataset/manifest.json")
    refs = [(r["id"], thumbnail(ROOT / r["file"])) for r in manifest if r["split"] == "train"]
    cols = len(arms)
    width = 224
    height = 258
    board = Image.new("RGB", (cols * width, len(names) * height + 34), "#161622")
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=16)
    for col, arm in enumerate(arms):
        draw.text(
            (col * width + 5, 7),
            {
                "baseline": "A   Base model",
                "full": "B   Strength 1.0",
                "half": "C   Strength 0.5",
                "zero": "Control   Strength 0",
            }[arm],
            fill="white",
            font=font,
        )
    report = {}
    for i, row in enumerate(names):
        name = row["id"]
        base_small = None
        report[name] = {}
        for j, arm in enumerate(arms):
            folder = ROOT / "evaluation" / ("baseline" if arm == "baseline" else f"checkpoints/{trial}/{arm}")
            path = folder / f"{name}_0.png"
            meta = read(folder / f"{name}.json")
            recipe = meta["recipe"]
            if digest(path) != meta["sha256"] or any(recipe[k] != v for k, v in row.items()):
                raise ValueError(f"Render does not match prompt/seed manifest: {path}")
            thumb = thumbnail(path, 128)
            if j == 0:
                base_small = thumb
            report[name][arm] = dict(
                **metrics(path, refs),
                mae_to_base=float(np.abs(thumb - base_small).mean()),
                adapter_sha256=recipe["adapter_sha256"],
            )
            x, y = j * width, 34 + i * height
            im = Image.open(path).convert("RGB")
            im.thumbnail((width - 4, height - 44), Image.Resampling.NEAREST)
            board.paste(im, (x + (width - im.width) // 2, y))
            label = row["prompt"].split(", ")[1]
            draw.multiline_text(
                (x + 4, y + height - 42),
                textwrap.fill(f"{name}  {label}", width=29),
                fill="white",
                font=ImageFont.load_default(size=13),
                spacing=0,
            )
    dest = ROOT / "evaluation/comparisons"
    board.save(dest / f"{trial}.png")
    write(dest / f"{trial}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", choices=["smoke", "pilot"])
    a = p.parse_args()
    rows = read(ROOT / "evaluation/prompts/fixed.json")
    if a.trial == "smoke":
        compare("smoke", rows[:1], ["baseline", "full"])
    else:
        compare("pilot", rows, ["baseline", "full", "half"])
