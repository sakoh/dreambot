"""Prepare two reviewed examples from the pilot and show their native asset budgets."""

import numpy as np
from common import ROOT, write
from PIL import Image, ImageDraw
from pixels import NEAR, convert, inspect, match_tile_borders
from review import sheet

out = ROOT / "evaluation/comparisons/examples"
out.mkdir(parents=True, exist_ok=True)
# Reviewed matte of p46: remove the warm studio backdrop, including the gap between legs.
source = np.array(Image.open(ROOT / "dataset/raw/p46_0.png").convert("RGB")).astype(int)
alpha = np.where(np.abs(source - source[0, 0]).max(axis=2) < 70, 0, 255)
rgba = np.dstack([source, alpha]).astype("uint8")
sprite = convert(Image.fromarray(rgba), "sprite")
# Native-size cleanup of the p46 crop. Lift the scarf and breastplate out of
# the shadow and remove the contact shadow carried over from the studio floor.
pen = ImageDraw.Draw(sprite)
pen.rectangle((0, 30, 23, 31), fill=(0, 0, 0, 0))
pen.line([(3, 29), (7, 29)], fill="#080812")
pen.line([(19, 29), (22, 29)], fill="#080812")
pen.line([(7, 4), (10, 4)], fill="#755789")
pen.line([(6, 6), (9, 6)], fill="#AD9E86")
pen.point((7, 7), fill="#AD9E86")
pen.line([(9, 8), (14, 9), (19, 7)], fill="#99475A")
pen.line([(11, 10), (15, 11), (19, 10)], fill="#99475A")
pen.line([(10, 11), (9, 14)], fill="#AD9E86")
# Merge two near-black iron shades to reserve the eighth color for garnet.
rgb = np.array(sprite)
rgb[(rgb[:, :, :3] == [36, 34, 40]).all(axis=2)] = (21, 19, 33, 255)
sprite = Image.fromarray(rgb)
# One block course from the blue wall study. Choose the repeat boundary by viewing a 4x4 field.
wall = Image.open(ROOT / "dataset/curated/p27.png")
tile = convert(wall.crop((80, 90, 280, 290)), "tile")
# For this repeat design carry the left/top mortar across both joins.
tile = match_tile_borders(tile)
report = {}
for kind, im in [("sprite", sprite), ("tile", tile)]:
    report[kind] = inspect(im, kind, repeat=kind == "tile")
    if report[kind]["errors"]:
        raise ValueError(report[kind])
    im.save(out / f"{kind}.png")
bg = Image.new("RGB", sprite.size, "#353353")
bg.paste(sprite, mask=sprite.getchannel("A"))
bg.resize((144, 192), NEAR).save(out / "sprite-6x.png")
field = Image.fromarray(np.tile(np.array(tile), (4, 4, 1)))
field.resize((192, 192), NEAR).save(out / "tile-repeat.png")
sheet(
    [("p46   24 x 32", out / "sprite-6x.png"), ("p27   8 x 8 repeated", out / "tile-repeat.png")],
    out / "preview.png",
    2,
    205,
    200,
)
write(out / "validation.json", report)
