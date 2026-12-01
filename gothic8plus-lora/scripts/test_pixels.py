import numpy as np
import pytest
from PIL import Image
from pixels import PALETTE, convert, inspect, quantize


def test_sprite_and_display_grid():
    im = Image.new("RGBA", (39, 37))
    im.paste((202, 122, 51, 255), (4, 7, 37, 33))
    prod = convert(im, "sprite")
    assert inspect(prod, "sprite")["errors"] == []
    zoom = prod.resize((72, 96), Image.Resampling.NEAREST)
    assert inspect(zoom, "sprite", 3)["errors"] == []
    zoom.putpixel((1, 1), (3, 2, 7, 128))
    assert "pixel grid" in inspect(zoom, "sprite", 3)["errors"]
    with pytest.raises(ValueError):
        convert(im.convert("RGB"), "sprite")


def test_each_tile_has_independent_budget():
    raw = Image.fromarray(PALETTE[np.arange(256).reshape(16, 16) % len(PALETTE)].astype("uint8"))
    assert "tile color count" in inspect(raw, "metatile")["errors"]
    result = convert(raw, "metatile")
    report = inspect(result, "metatile")
    assert not report["errors"]
    assert report["opaque_colors"] > 8
    assert max(report["tile_counts"]) == 8
    assert "opposite borders differ" in inspect(result, "metatile", repeat=True)["errors"]


def test_transparency_and_dimensions():
    im = Image.new("RGBA", (8, 8), (3, 7, 1, 125))
    r = inspect(im, "sprite")
    assert set(("dimensions", "outside master palette", "partial alpha")) <= set(r["errors"])
    assert "missing subject or sprite transparency" in inspect(quantize(im, 8), "tile")["errors"]
