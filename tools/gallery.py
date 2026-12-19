"""Refresh aggregate counts and fill missing previews from an annotated dataset."""

import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT / "src"))

from asoul_vision.assets import write_json  # noqa: E402
from asoul_vision.catalog import load_outfits  # noqa: E402

CATALOG = ROOT / "catalog/outfits.json"

# Light tints of the member colors in desktop/ui/overlay.js.
BACKGROUNDS = {
    "bella": "#f6dfdc",
    "diana": "#f9e6eb",
    "eileen": "#e1e3eb",
    "fiona": "#f6dde7",
    "gladys": "#e7e2f4",
}


def representative(items):
    def score(pair):
        row, person = pair
        left, top, right, bottom = person["box"]
        return row["source"] == "reference-sheet", min(right - left, bottom - top), -len(row["people"])

    return max(items, key=score)


def save_preview(dataset, target, row, person, *, height=None, center=None, top=0):
    with Image.open(dataset / row["image"]) as source:
        oriented = ImageOps.exif_transpose(source)
        crop = oriented.crop(person["box"]).convert("RGBA")
    with Image.open(dataset / person["mask"]) as mask:
        alpha = mask.convert("L")
        if alpha.size == oriented.size:
            alpha = alpha.crop(person["box"])
        if alpha.size != crop.size:
            raise ValueError(f"Preview mask dimensions differ for {person['outfit_id']}")
        crop.putalpha(alpha)
    # Frame the face and upper body. The arms or a train can extend much
    # further to one side, so center on the head, not the whole silhouette.
    if height is None:
        height = 0.39 if row["source"] == "reference-sheet" else min(1, 1.12 * crop.width / crop.height)
    h = max(1, round(height * crop.height))
    y = round(top * crop.height)
    if center is None:
        band = crop.getchannel("A").crop((0, y + h // 5, crop.width, y + h // 3))
        bounds = band.getbbox()
        x = (bounds[0] + bounds[2]) // 2 if bounds else crop.width // 2
    else:
        x = round(center * crop.width)
    half = max(1, round(h * 160 / 342))
    portrait = crop.crop((x - half, y, x + half, y + h))
    portrait = portrait.resize((320, 342), Image.Resampling.LANCZOS)
    card = Image.new("RGB", (320, 360), BACKGROUNDS[person["member"]])
    card.paste(portrait, (0, 18), portrait)
    card.save(target, quality=92)


def approved_counts(database, roster):
    """Count approved images once per hash and people once per reviewed view."""
    counts = Counter()
    images = set()
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for digest, member, key in db.execute("""
            SELECT s.sha256, s.member, s.outfit_id FROM sheets s
            JOIN views v ON v.sheet=s.id WHERE s.status='known'
        """):
            if not digest or key not in roster or roster[key]["member"] != member:
                raise ValueError(f"Invalid approved image or outfit: {key}")
            images.add(digest)
            counts[key] += 1
    return len(images), counts


def scan_snapshot(dataset, roster, missing):
    images = 0
    counts = Counter()
    candidates = defaultdict(list)
    with (dataset / "annotations.jsonl").open(encoding="utf-8") as annotations:
        for line in annotations:
            row = json.loads(line)
            images += 1
            for person in row["people"]:
                key = person.get("outfit_id")
                if not key:
                    continue
                if key not in roster or person["member"] != roster[key]["member"]:
                    raise ValueError(f"Unexpected member or outfit ID: {key}")
                counts[key] += 1
                if (
                    key in missing
                    and person.get("mask")
                    and person.get("mask_kind", "silhouette") == "silhouette"
                ):
                    candidates[key].append((row, person))
    return images, counts, candidates


def build(dataset=ROOT / "dataset", destination=ROOT / "site/media"):
    dataset, destination = Path(dataset), Path(destination)
    roster = load_outfits(CATALOG)
    destination.mkdir(parents=True, exist_ok=True)
    missing = {key for key in roster if not (destination / f"{key}.webp").is_file()}
    database = dataset / "review/labels.sqlite3"
    candidates = {}
    if database.is_file():
        # The training snapshot can lag behind the approved gallery.
        images, counts = approved_counts(database, roster)
        if missing and (dataset / "annotations.jsonl").is_file():
            _, _, candidates = scan_snapshot(dataset, roster, missing)
    else:
        images, counts, candidates = scan_snapshot(dataset, roster, missing)
    for key, items in candidates.items():
        save_preview(dataset, destination / f"{key}.webp", *representative(items))
    write_json(destination.parent / "stats.json", {"images": images, "counts": dict(sorted(counts.items()))})


if __name__ == "__main__":
    build()
