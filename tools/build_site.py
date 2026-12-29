"""Build the public outfit guide and paginated recording indexes without training data."""

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

# Cloudflare Pages runs this file directly without installing the inference stack.
ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT / "src"))

from asoul_vision.catalog import load_outfits  # noqa: E402

SITE = ROOT / "site"
CATALOG = ROOT / "catalog/outfits.json"
ASSETS = (
    "gallery.js",
    "style.css",
    "logo.png",
    "github.svg",
    "bilibili.ico",
    "media/scene-1-annotated.webp",
    "fonts/guide-regular.woff2",
    "fonts/guide-bold.woff2",
    "fonts/OFL.txt",
)
PAGE_SIZE = 12


def public_catalog():
    """Join public counts to stable IDs. No training data is needed for a site build."""
    roster = load_outfits(CATALOG)
    stats = json.loads((SITE / "stats.json").read_text(encoding="utf-8"))
    if not isinstance(stats, dict) or set(stats) != {"images", "counts"}:
        raise ValueError("Expected only images and counts in site/stats.json")
    images, counts = stats["images"], stats["counts"]
    if type(images) is not int or images < 0 or not isinstance(counts, dict):
        raise ValueError("Invalid public image statistics")
    for key, count in counts.items():
        if key not in roster or type(count) is not int or count < 0:
            raise ValueError(f"Unknown outfit or invalid sample count: {key}")
    outfits = []
    for key, item in roster.items():
        preview = SITE / "media" / f"{key}.webp"
        outfits.append(
            dict(item, count=counts.get(key, 0), preview=preview.name if preview.is_file() else None)
        )
    return {"images": images, "outfits": outfits}


def recording_pages(outfits):
    videos = {item["id"]: [] for item in outfits}
    archive = []
    seen = set()
    records = json.loads((SITE / "recordings.json").read_text("utf8"))
    for record in records:
        bvid = record["bvid"]
        if not re.fullmatch(r"BV[0-9A-Za-z]{10}", bvid) or bvid in seen:
            raise ValueError(f"Invalid or duplicate video: {bvid}")
        seen.add(bvid)
        date = record["date"]
        datetime.strptime(date, "%Y-%m-%dT%H:%M" if "T" in date else "%Y-%m-%d")
        if not record["title"].strip() or not record["up"].strip():
            raise ValueError(f"Missing title or uploader: {bvid}")
        points = record["outfits"]
        # Older lists contain outfit IDs only. New records map each ID to a timestamp.
        if not isinstance(points, (dict, list)):
            raise ValueError(f"Invalid outfit list for {bvid}")
        if not points:
            raise ValueError(f"Recording has no confirmed outfits: {bvid}")
        # Only publish the fields used by the two views.
        summary = dict(bvid=bvid, title=record["title"], up=record["up"], date=date)
        archive.append(dict(summary, outfits=points if isinstance(points, dict) else dict.fromkeys(points)))
        for key in dict.fromkeys(points):
            if key not in videos:
                raise ValueError(f"Unknown outfit {key} for {bvid}")
            entry = summary.copy()
            if isinstance(points, dict):
                point = points[key]
                if not isinstance(point, list) or len(point) != 2:
                    raise ValueError(f"Invalid timestamp for {bvid} / {key}")
                part, seconds = point
                if type(part) is not int or part < 1 or type(seconds) is not int or seconds < 0:
                    raise ValueError(f"Invalid timestamp for {bvid} / {key}")
                entry.update(part=part, seconds=seconds)
            videos[key].append(entry)
    for entries in videos.values():
        entries.sort(key=lambda entry: entry["date"], reverse=True)
    archive.sort(key=lambda record: record["date"], reverse=True)
    return videos, archive


def encode_json(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf8")


def write_pages(staging):
    catalog = public_catalog()
    assets = hashlib.sha256()

    def write(name, data):
        assets.update(name.encode("utf8"))
        assets.update(data)
        path = staging / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    for name in ASSETS:
        write(name, (SITE / name).read_bytes())

    videos, archive = recording_pages(catalog["outfits"])
    write("media/recordings.json", encode_json(archive))
    for start in range(0, len(archive), PAGE_SIZE):
        page = start // PAGE_SIZE + 1
        entries = archive[start : start + PAGE_SIZE]
        write(f"media/recordings/{page}.json", encode_json(entries))
        for record in entries:
            write(f"media/recordings/{record['bvid']}.json", encode_json(dict(page=page, record=record)))
    for item in catalog["outfits"]:
        key = item["id"]
        item["route"] = key
        if item["preview"]:
            name = "media/" + item["preview"]
            write(name, (SITE / name).read_bytes())
        entries = videos[key]
        item["video_count"] = len(entries)
        for start in range(0, len(entries), PAGE_SIZE):
            page = start // PAGE_SIZE + 1
            write(f"media/videos/{key}/{page}.json", encode_json(entries[start : start + PAGE_SIZE]))
    write("media/catalog.json", encode_json(catalog))

    revision = assets.hexdigest()[:12]
    template = (SITE / "index.html").read_text(encoding="utf8")
    template = template.replace('data-page-size=""', f'data-page-size="{PAGE_SIZE}"')
    template = template.replace('data-count=""', f'data-count="{len(archive)}"')
    for name in ASSETS:
        template = template.replace(f'"{name}"', f'"{name}?v={revision}"')
    (staging / "index.html").write_text(template, encoding="utf8")
    nested = template.replace("<head>", '<head>\n  <base href="../">', 1)
    for item in catalog["outfits"]:
        folder = staging / item["route"]
        folder.mkdir()
        page = nested.replace("<body>", f'<body data-outfit="{item["id"]}">', 1)
        (folder / "index.html").write_text(page, encoding="utf8")


def rename_directory(source: Path, target: Path) -> None:
    # On Windows, a server or indexer can briefly hold a newly written file open.
    for delay in (0.05, 0.1, 0.2, 0.4):
        try:
            source.rename(target)
            return
        except PermissionError:
            time.sleep(delay)
    source.rename(target)


def build(output: Path) -> None:
    output = Path(output).resolve()
    if output == SITE or output in SITE.parents or SITE in output.parents:
        raise ValueError("Use a separate output directory, e.g. dist/site")
    if (
        output.exists()
        and any(output.iterdir())
        and not all((output / name).is_file() for name in ("index.html", "gallery.js", "media/catalog.json"))
    ):
        raise ValueError(f"Expected an empty directory or an existing gallery build: {output}")

    # Replace the whole previous build so retired routes and sample sheets cannot
    # survive a rebuild. Never copy unlisted files from the source directory.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "site"
        write_pages(staging)
        previous = Path(tmp) / "previous"
        if output.exists():
            rename_directory(output, previous)
        try:
            rename_directory(staging, output)
        except OSError:
            if previous.exists():
                rename_directory(previous, output)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.output)
