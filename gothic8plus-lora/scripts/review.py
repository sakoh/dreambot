"""Display original candidates, or prepare gridded concept references after visual review."""

import argparse

import numpy as np
from common import ROOT, digest, read, write
from PIL import Image, ImageDraw, ImageFont
from pixels import NEAR, quantize


def sheet(items, dest, columns=6, width=160, height=148):
    board = Image.new(
        "RGB", (width * columns, (height + 23) * ((len(items) + columns - 1) // columns)), "#141423"
    )
    draw = ImageDraw.Draw(board)
    for i, (label, path) in enumerate(items):
        im = Image.open(path).convert("RGB")
        im.thumbnail((width - 2, height), NEAR)
        x, y = (i % columns) * width, (i // columns) * (height + 23)
        board.paste(im, (x + (width - im.width) // 2, y + (height - im.height) // 2))
        draw.text((x + 5, y + height + 2), label, fill="white", font=ImageFont.load_default(size=14))
    dest.parent.mkdir(parents=True, exist_ok=True)
    board.save(dest)


def prepare():
    decisions = read(ROOT / "dataset/review.json")
    manifest = []
    sources = {}
    seen = set()
    for row in read(ROOT / "configs/candidates.json"):
        name = row["id"]
        review = decisions[name]
        src = ROOT / f"dataset/raw/{name}_0.png"
        provenance = read(src.with_name(name + ".json"))
        if digest(src) != provenance["sha256"]:
            raise ValueError(f"Raw image changed: {name}")
        if any(provenance["recipe"].get(k) != v for k, v in row.items()):
            raise ValueError(f"Generation recipe changed: {name}")
        sources[name] = provenance["sha256"]
        if not review.get("caption"):
            continue
        dest = "curated" if row["split"] == "train" else "validation"
        path = ROOT / f"dataset/{dest}/{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        im = Image.open(src)
        # Common 4x logical grid with an explicit palette. Preserve framing/aspect.
        logical = im.convert("RGB").resize((im.width // 4, im.height // 4), NEAR)
        if review.get("matte"):
            # The three reviewed studio backdrops also show through holes in silhouettes.
            rgb = np.array(logical).astype(int)
            matte = np.abs(rgb - rgb[0, 0]).max(axis=2) < 45
            rgb[matte] = (53, 51, 83)
            logical = Image.fromarray(rgb.astype("uint8"))
        reference = quantize(logical, 16)
        reference.resize(im.size, NEAR).convert("RGB").save(path)
        sha = digest(path)
        if sha in seen:
            raise ValueError("Duplicate curated image")
        seen.add(sha)
        cap = ROOT / f"dataset/captions/{name}.txt" if dest == "curated" else path.with_suffix(".txt")
        cap.parent.mkdir(parents=True, exist_ok=True)
        caption = "gothic8plus, " + review["caption"]
        cap.write_text(caption + "\n")
        manifest.append(
            dict(
                id=name,
                split=row["split"],
                raw_sha256=provenance["sha256"],
                sha256=sha,
                file=str(path.relative_to(ROOT)),
                caption=str(cap.relative_to(ROOT)),
                caption_sha256=digest(cap),
                recipe=provenance["recipe"],
            )
        )
    write(ROOT / "dataset/manifest.json", manifest)
    write(ROOT / "dataset/raw-checksums.json", sources)
    sheet(
        [(r["id"] + " " + r["split"], ROOT / r["file"]) for r in manifest],
        ROOT / "evaluation/comparisons/references.png",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["sheet", "prepare"])
    if p.parse_args().action == "sheet":
        sheet(
            [(f.stem[:3], f) for f in sorted((ROOT / "dataset/raw").glob("*.png"))],
            ROOT / "evaluation/comparisons/candidates.png",
        )
    else:
        prepare()
