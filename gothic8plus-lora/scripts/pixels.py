"""Convert a prepared cutout/tile or validate an existing production asset."""

import argparse
import json

import numpy as np
from common import ROOT, read
from PIL import Image, ImageColor, ImageOps

RULES = read(ROOT / "specs/asset-constraints.json")
RAMPS = read(ROOT / "specs/palette.json")["ramps"]
if any(not 1 <= len(ramp) <= RULES["max_shades_per_material"] for ramp in RAMPS.values()):
    raise ValueError("Invalid master ramp length")
PALETTE = np.array(
    [ImageColor.getrgb(c) for ramp in RAMPS.values() for c in ramp],
    dtype=np.int32,
)
if len(PALETTE) > RULES["master_color_limit"] or len(set(map(tuple, PALETTE))) != len(PALETTE):
    raise ValueError("Master palette exceeds the budget or contains duplicate entries")
NEAR = Image.Resampling.NEAREST


def quantize(image, limit):
    a = np.array(image.convert("RGBA"))
    visible = a[:, :, 3] >= 128
    rgb, counts = np.unique(a[:, :, :3][visible], axis=0, return_counts=True)
    if len(rgb):
        distance = ((rgb[:, None] - PALETTE) ** 2).sum(axis=2)
        # Greedy weighted palette selection minimizes remaining squared sRGB error.
        best = np.full(len(rgb), 3 * 256**2)
        chosen = []
        for _ in range(limit):
            gain = (np.maximum(0, best[:, None] - distance) * counts[:, None]).sum(axis=0)
            index = int(gain.argmax())
            if gain[index] == 0:
                break
            chosen.append(index)
            best = np.minimum(best, distance[:, index])
        colors = PALETTE[chosen]
        pixels = a[:, :, :3][visible].astype(int)
        a[:, :, :3][visible] = colors[((pixels[:, None] - colors) ** 2).sum(axis=2).argmin(axis=1)]
    a[:, :, 3] = visible.astype("uint8") * 255
    a[~visible] = 0
    return Image.fromarray(a)


def convert(image, kind):
    size = tuple(RULES[kind])
    image = image.convert("RGBA")
    if kind == "sprite":
        bbox = image.getchannel("A").getbbox()
        if not bbox or image.getchannel("A").getextrema()[0] == 255:
            raise ValueError("Supply a cutout with a transparent background for sprites")
        fitted = ImageOps.contain(image.crop(bbox), size, method=NEAR)
        canvas = Image.new("RGBA", size)
        canvas.paste(fitted, ((size[0] - fitted.width) // 2, size[1] - fitted.height))
        return quantize(canvas, RULES["sprite_color_limit"])
    if image.width * size[1] != image.height * size[0]:
        raise ValueError("Crop to the target aspect ratio before conversion")
    image = image.resize(size, NEAR)
    if kind == "screen":
        return quantize(image, len(PALETTE))
    for y in range(0, size[1], 8):
        for x in range(0, size[0], 8):
            box = (x, y, x + 8, y + 8)
            image.paste(quantize(image.crop(box), RULES["tile_color_limit"]), box)
    return image


def match_tile_borders(tile):
    """Close a single base tile with the same top/bottom and left/right edge pixels."""
    if tile.size != tuple(RULES["tile"]):
        raise ValueError("Border repair expects one logical base tile")
    tile = tile.copy()
    tile.paste(tile.crop((0, 0, 1, tile.height)), (tile.width - 1, 0))
    tile.paste(tile.crop((0, 0, tile.width, 1)), (0, tile.height - 1))
    return tile


def inspect(image, kind, scale=1, repeat=False):
    if scale < 1:
        raise ValueError("scale must be a positive integer")
    a = np.array(image.convert("RGBA"))
    errors = []
    if image.size != tuple(n * scale for n in RULES[kind]):
        errors.append("dimensions")
    logical = a[::scale, ::scale]
    expanded = logical.repeat(scale, 0).repeat(scale, 1)
    if not np.array_equal(expanded, a):
        errors.append("pixel grid")
    alpha = logical[:, :, 3]
    if not np.isin(alpha, RULES["alpha_values"]).all():
        errors.append("partial alpha")
    visible = alpha != 0
    if not visible.any() or (kind == "sprite" and visible.all()):
        errors.append("missing subject or sprite transparency")
    if kind in ("tile", "metatile", "screen") and not visible.all():
        errors.append("background must be opaque")
    colors = set(map(tuple, logical[:, :, :3][visible]))
    if colors - set(map(tuple, PALETTE)):
        errors.append("outside master palette")
    if kind == "sprite" and len(colors) > RULES["sprite_color_limit"]:
        errors.append("sprite color count")
    tile_counts = []
    if kind in ("tile", "metatile"):
        for y in range(0, len(logical), 8):
            for x in range(0, logical.shape[1], 8):
                tile = logical[y : y + 8, x : x + 8]
                tile_counts.append(len(np.unique(tile[:, :, :3][tile[:, :, 3] > 0], axis=0)))
        if max(tile_counts) > RULES["tile_color_limit"]:
            errors.append("tile color count")
    seams = {}
    for axis, (first, last) in enumerate(((logical[0], logical[-1]), (logical[:, 0], logical[:, -1]))):
        seams[("vertical", "horizontal")[axis]] = float(np.any(first != last, axis=1).mean())
    if repeat and any(seams.values()):
        errors.append("opposite borders differ")
    return dict(errors=errors, opaque_colors=len(colors), tile_counts=tile_counts, seam_mismatch=seams)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["sprite", "tile", "metatile", "screen"])
    p.add_argument("image")
    p.add_argument("--output", help="convert first, then validate and write a PNG")
    p.add_argument("--scale", type=int, default=1, help="integer display scale")
    p.add_argument("--repeat", action="store_true", help="require identical opposite borders")
    p.add_argument(
        "--match-borders",
        action="store_true",
        help="carry a base tile's top and left edges across the repeat",
    )
    opt = p.parse_args()
    if opt.scale < 1:
        p.error("--scale must be a positive integer")
    if opt.match_borders and (opt.kind != "tile" or not opt.output):
        p.error("--match-borders requires tile and --output")
    with Image.open(opt.image) as im:
        if opt.output:
            im = convert(im, opt.kind)
            if opt.match_borders:
                im = match_tile_borders(im)
            im = im.resize((im.width * opt.scale, im.height * opt.scale), NEAR)
        report = inspect(im, opt.kind, opt.scale, opt.repeat)
        print(json.dumps(report))
        if report["errors"]:
            raise SystemExit(1)
        if opt.output:
            im.save(opt.output, format="PNG")
