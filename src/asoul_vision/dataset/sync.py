"""Merge approved views into the local training set, by original image hash."""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from uuid import uuid4

from PIL import Image

from ..annotation.dataset import Store, intersect
from ..assets import atomic_write, digest
from ..catalog import load_outfits
from ..data import training_records
from .partition import assign_splits, foreground_groups, refresh_selection


def _json(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode()


def _path(dataset, name):
    target = (dataset / name).resolve()
    if not target.is_relative_to(dataset) or target == dataset:
        raise ValueError(f"Unsafe dataset path {name}")
    return target


def _load(path, default):
    return json.loads(path.read_text("utf8")) if path.exists() else default


def _copy(source, target):
    if source == target or target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        part = Path(tmp) / "image"
        try:
            os.link(source, part)
        except OSError:
            shutil.copy2(source, part)
        part.replace(target)


def _commit(dataset, changes):
    # All assets are immutable and already present. Roll back metadata on write failure.
    originals = {}
    try:
        for rel, data in changes.items():
            target = _path(dataset, rel)
            current = target.read_bytes() if target.exists() else None
            if current != data:
                originals[target] = current
                atomic_write(target, data)
    except BaseException:
        for path, prior in originals.items():
            if prior is None:
                path.unlink(missing_ok=True)
            else:
                atomic_write(path, prior)
        raise


def _files(rows):
    for row in rows:
        yield row["image"]
        for person in row["people"]:
            yield person["mask"]
            if person.get("clothing_mask"):
                yield person["clothing_mask"]


def _review_id(store, source, dry_run):
    """Bind this manifest to its review database independently of filenames and labels."""
    setting = "training_source_id"
    db = store.db
    item = db.execute("SELECT value FROM settings WHERE key=?", (setting,)).fetchone()
    if source is not None:
        if not item or not item[0] or item[0] != source.get("id"):
            raise ValueError("标注库与已有训练清单不匹配，请恢复原标注库后再同步。")
        return item[0]

    # Upgrade an unbound dataset. A real deletion leaves the AUTOINCREMENT
    # high-water mark intact, even after the last image has been removed.
    if (store.dataset / "annotations.jsonl").is_file():
        owned = {r["id"] for r in training_records(store.dataset) if r.get("reviewed")}
        if owned:
            present = {r[0] for r in db.execute("SELECT DISTINCT sha256 FROM sheets")}
            if owned.isdisjoint(present):
                last = db.execute("SELECT seq FROM sqlite_sequence WHERE name='sheets'").fetchone()
                if present or not last or last[0] < len(owned):
                    raise ValueError("已有训练清单与标注库没有共同来源，请核对数据集。")
    if not item and not dry_run:
        # Publish the DB identity before publishing the manifest. An interrupted
        # first sync can then safely reuse that identity on the next attempt.
        with db:
            db.execute("INSERT OR IGNORE INTO settings(key,value) VALUES(?,?)", (setting, uuid4().hex))
        item = db.execute("SELECT value FROM settings WHERE key=?", (setting,)).fetchone()
    return item[0] if item else None


def _training_context(context, rows, blocked):
    """Only retain a manual full-frame review for the exact reviewed set of boxes."""
    valid = []
    for entry in context.get("train_reviewed_full_frames", []):
        key = entry.get("frame")
        row = rows.get(key)
        if not row or key in blocked or row["kind"] != "frame" or row["split"] != "train":
            continue
        if entry.get("boxes") == [person["box"] for person in row["people"]]:
            valid.append(entry)
    return dict(context, train_reviewed_full_frames=valid)


def _approved(store, previous, dry_run):
    dataset = store.dataset
    rows, sources, masks = {}, {}, {}
    pending = {x[0] for x in store.db.execute("SELECT sha256 FROM sheets WHERE status='pending'")}
    sql = """SELECT s.*, v.seq,v.box,v.roi,v.mask,v.cloth FROM sheets s
             LEFT JOIN views v ON s.id=v.sheet WHERE s.status='known'
             ORDER BY s.sha256,s.id,v.seq"""
    for view in store.db.execute(sql):
        key = view["sha256"]
        if not re.fullmatch("[0-9a-f]{64}", key) or view["seq"] is None:
            raise ValueError(f"Invalid approved sheet {view['id']}")
        if key not in rows:
            source = store.resolve_source(view["path"])
            old = previous.get(key, {})
            if not source.is_file() or source.stat().st_size != view["nbytes"]:
                raise ValueError(f"Missing or modified original {source}")
            image = f"images/{key}{source.suffix.lower()}"
            target = _path(dataset, image)
            if not target.exists() or source.stat().st_mtime_ns != view["mtime"] or not old:
                if digest(source) != key or (target.exists() and digest(target) != key):
                    raise ValueError(f"Source hash mismatch {source}")
            if not dry_run:
                _copy(source, target)
            sources[key] = source
            sheet = not view["path"].startswith("@frames/")
            name = (view["notes"] or "").split("\n")[0].replace("\\", "/").rsplit("/", 1)[-1]
            bvid = re.search(r"BV[A-Za-z0-9]{10}", name)
            origin = "reference-sheet" if sheet else bvid[0] if bvid else "import"
            rows[key] = dict(id=key, image=image, width=view["width"], height=view["height"],
                             source=old.get("source", origin), group=old.get("group", key),
                             people=[], kind="sheet" if sheet else "frame",
                             split=old.get("split", "train"), original_name=old.get("original_name", name),
                             reviewed=True)
        row = rows[key]
        if row["kind"] == "frame" and (not view["is_complete"] or key in pending):
            row["annotation_scope"] = "outfit_cards"
        if not store.catalog.contains(view["member"], view["outfit_id"]):
            raise ValueError(f"Unknown outfit in sheet {view['id']}")
        box, roi = tuple(json.loads(view["box"])), tuple(json.loads(view["roi"]))
        if intersect((0, 0, row["width"], row["height"]), box) != box or intersect(box, roi) != roi:
            raise ValueError(f"Invalid box in sheet {view['id']}")
        person = dict(member=view["member"], outfit_id=view["outfit_id"], box=list(box),
                      roi=list(roi), mask_kind="silhouette")
        for kind, column in (("mask", "mask"), ("clothing_mask", "cloth")):
            blob = view[column]
            if not blob and kind == "clothing_mask":
                continue
            with Image.open(io.BytesIO(blob)) as im:
                if im.size != (box[2] - box[0], box[3] - box[1]):
                    raise ValueError(f"Misaligned {kind} in sheet {view['id']}")
            rel = f"masks/{sha256(blob).hexdigest()}.png"
            person[kind] = rel
            target = _path(dataset, rel)
            if not target.exists() and not dry_run:
                atomic_write(target, blob)
            masks[rel] = target if target.exists() else blob
        row["people"].append(person)
    return rows, sources, masks, pending


def sync_dataset(dataset, *, dry_run=False, catalog_path=None):
    """Reconcile the review-owned subset. Preserve records imported from other sources."""
    dataset = Path(dataset).resolve()
    marker = dataset / "splits/source.json"
    source = _load(marker, None)
    if marker.exists() and (not isinstance(source, dict) or source.get("kind") != "review"):
        raise ValueError("组合训练集不能同步。请在原标注库同步，再重新组合。")
    db = dataset / "review/labels.sqlite3"
    if not db.is_file() or not db.stat().st_size:
        raise FileNotFoundError(f"请先打开标注台，未找到 {db}")
    with closing(Store(db, dataset=dataset, readonly=dry_run, catalog_path=catalog_path)) as store:
        review_id = _review_id(store, source, dry_run)
        store.db.execute("BEGIN" if dry_run else "BEGIN IMMEDIATE")
        previous = {}
        if (dataset / "annotations.jsonl").exists():
            previous = {r["id"]: r for r in training_records(dataset)}
        rows, sources, masks, pending = _approved(store, previous, dry_run)
        for key, old in previous.items():
            if not old.get("reviewed") and key not in rows:
                rows[key] = old
                sources[key] = _path(dataset, old["image"])
                for p in old["people"]:
                    masks[p["mask"]] = _path(dataset, p["mask"])
        added, removed = rows.keys() - previous.keys(), previous.keys() - rows.keys()
        common = rows.keys() & previous.keys()
        selection = _load(dataset / "splits/selection.json", {"version": 1, "exclude_from_fit": {}})
        # Keep only hashes and split assignments while samples are out of the manifest.
        # No image, label or mask is recoverable from this index.
        reserved = _load(dataset / "splits/reserved.json", {})
        held = selection["exclude_from_fit"]
        for key in removed:
            reserved[key] = {"split": previous[key]["split"], "reason": held.get(key)}
        fresh = added - reserved.keys()
        for key in added:
            if saved := reserved.pop(key, None):
                rows[key]["split"] = saved["split"]
                if saved["reason"]:
                    held[key] = saved["reason"]
        if added or any(rows[k] != previous[k] for k in common):
            clusters = foreground_groups(rows, sources, masks, None if dry_run else dataset / ".cache/foreground")
            assign_splits(rows, clusters, fresh, held)
        moved = sum(rows[k]["split"] != previous[k]["split"] for k in common)
        outfits = {p["outfit_id"] for key in fresh for p in rows[key]["people"]}
        distribution = {oid: dict(train=0, val=0, test=0) for oid in sorted(outfits)}
        for row in rows.values():
            for person in row["people"]:
                oid = person["outfit_id"]
                if oid in distribution:
                    distribution[oid][row["split"]] += 1
        updated = sum(rows[k] != previous[k] for k in common)
        refresh_selection(selection, rows)
        ordered = [rows[k] for k in sorted(rows)]
        annotations = b"".join((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                               for row in ordered)
        groups, overrides = {}, {}
        for r in ordered:
            if groups.setdefault(r["group"], r["split"]) != r["split"]:
                overrides[r["id"]] = r["split"]
        fingerprint = sha256(annotations).hexdigest()
        partition = _json(dict(version=2, annotations_sha256=fingerprint, groups=groups, image_overrides=overrides))
        selection.update(annotations_sha256=fingerprint, partition_sha256=sha256(partition).hexdigest())
        counts = dict(images=len(rows), people=sum(len(r["people"]) for r in ordered),
                      splits=dict(Counter(r["split"] for r in ordered)))
        changes = {"annotations.jsonl": annotations, "training-partition.json": partition,
                   "splits/selection.json": _json(selection), "splits/reserved.json": _json(reserved), "summary.json": _json(counts)}
        changes["splits/source.json"] = _json(dict(kind="review", id=review_id))
        context = _load(dataset / "splits/context.json", {})
        blocked = pending | set(selection["exclude_from_fit"])
        changes["splits/context.json"] = _json(_training_context(context, rows, blocked))
        if not dry_run:
            _commit(dataset, changes)
            retired = set(_files(r for r in previous.values() if r.get("reviewed"))) - set(_files(ordered))
            for name in retired:
                if re.fullmatch(r"(?:images|masks)/[0-9a-f]{64}\.[a-z0-9]+", name):
                    target = _path(dataset, name)
                    if target == dataset / name:
                        target.unlink(missing_ok=True)
        return dict(**counts, added=len(added), updated=updated, removed=len(removed),
                    unchanged=len(common)-updated, repartitioned=moved, dry_run=dry_run,
                    added_splits=dict(Counter(rows[k]["split"] for k in added)), outfit_splits=distribution)


def check_dataset(dataset, *, catalog_path=None):
    dataset = Path(dataset).resolve()
    catalog = load_outfits(path=catalog_path)
    rows = list(training_records(dataset))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image ID")
    selection = _load(dataset / "splits/selection.json", {})
    for k, name in (("annotations_sha256", "annotations.jsonl"), ("partition_sha256", "training-partition.json")):
        if selection.get(k) != digest(dataset / name):
            raise ValueError(f"Stale selection for {name}")
    for row in rows:
        image = _path(dataset, row["image"])
        if digest(image) != row["id"] or row["split"] not in ("train", "val", "test"):
            raise ValueError(f"Invalid image or partition {image}")
        with Image.open(image) as im:
            size = im.size[::-1] if im.getexif().get(274) in (5, 6, 7, 8) else im.size
            if size != (row["width"], row["height"]):
                raise ValueError(f"Image dimensions changed {image}")
        for p in row["people"]:
            if catalog[p["outfit_id"]]["member"] != p["member"]:
                raise ValueError(f"Invalid label {p['outfit_id']}")
            x, y, r, b = p["box"]
            for field in ("mask", "clothing_mask"):
                if p.get(field):
                    file = _path(dataset, p[field])
                    with Image.open(file) as layer:
                        if layer.size != (r-x, b-y) or digest(file) != file.stem:
                            raise ValueError(f"Invalid mask {file}")
    return {"images": len(rows), "people": sum(len(r["people"]) for r in rows),
            "outfits": len({p["outfit_id"] for r in rows for p in r["people"]})}
