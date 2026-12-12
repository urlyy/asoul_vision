# /// script
# requires-python = ">=3.10"
# dependencies = ["fonttools[woff]==4.60.1"]
# ///
"""Run `uv run tools/site_fonts.py` after changing site text or outfit names."""

import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

from fontTools import subset
from fontTools.ttLib import TTFont

SITE = Path(__file__).resolve().parents[1] / "site"
SOURCE = "https://raw.githubusercontent.com/lxgw/LxgwWenKai/v1.250/"
CHECKSUMS = {
    "fonts/TTF/LXGWWenKai-Regular.ttf": "67bf3eba16f89862dc8f7e7b7c8ccf8d6477a479af1b72d0cf8b4fcb27336910",
    "fonts/TTF/LXGWWenKai-Bold.ttf": "19578bd6975cd7183066aaebe86da21c95928d4c9786ae6974f237a660dca62d",
    "OFL.txt": "932999b6451e2c5b61f93c9d9a34d22742f81e41a192d2ad65acc300ba942298",
}


def source_file(name):
    with urlopen(SOURCE + name, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"Unexpected font source: {name}")
    return data


def build():
    output = SITE / "fonts"
    output.mkdir(exist_ok=True)
    # Include both weights for every page, including dynamic labels and tooltips.
    text = "".join(
        (SITE / name).read_text("utf8")
        for name in (
            "index.html",
            "gallery.js",
            "style.css",
            "recordings.json",
        )
    )
    text += (SITE.parent / "catalog/outfits.json").read_text("utf8")
    codepoints = set(range(32, 127)) | set(map(ord, text))
    (output / "OFL.txt").write_bytes(source_file("OFL.txt"))
    for weight in ("Regular", "Bold"):
        source = source_file(f"fonts/TTF/LXGWWenKai-{weight}.ttf")
        font = TTFont(BytesIO(source), recalcTimestamp=False)
        options = subset.Options()
        options.name_IDs = ["*"]
        subsetter = subset.Subsetter(options=options)
        subsetter.populate(unicodes=codepoints)
        subsetter.subset(font)
        names = font["name"]
        for key, value in (
            (1, "Guide WenKai"),
            (3, f"Guide WenKai {weight} 1.250"),
            (4, f"Guide WenKai {weight}"),
            (6, f"GuideWenKai-{weight}"),
        ):
            names.setName(value, key, 3, 1, 0x409)
        font.flavor = "woff2"
        font.save(output / f"guide-{weight.lower()}.woff2")


if __name__ == "__main__":
    build()
