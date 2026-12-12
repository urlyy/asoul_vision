"""Keep visually matching cards together. Recording identifiers never affect this decision."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ..assets import atomic_write


def _describe(source, row, masks, cache):
    # Content-address the small foreground descriptor, including each mask digest.
    key = sha256(json.dumps([row["id"], row["people"]], sort_keys=True).encode()).hexdigest()
    path = cache / key[:2] / key if cache else None
    if path and path.is_file():
        data = path.read_bytes()
        if len(data) == len(row["people"]) * 44 * 32 * 4:
            return np.frombuffer(data, np.uint8).reshape(-1, 44, 32, 4)
    cards = []
    with Image.open(source) as im:
        image = ImageOps.exif_transpose(im)
        for p in row["people"]:
            crop = image.crop(p["box"]).convert("RGB").resize((32, 44), Image.Resampling.BILINEAR)
            raw = masks[p["mask"]]
            with Image.open(io.BytesIO(raw) if isinstance(raw, bytes) else raw) as layer:
                mask = layer.convert("L").resize(crop.size, Image.Resampling.BILINEAR)
            crop.putalpha(mask)
            cards.append(np.asarray(crop))
    data = np.stack(cards)
    if path:
        atomic_write(path, data.tobytes())
    return data


def isolate(rows, sources, masks, held, cache: Path | None = None):
    """Group near-identical foregrounds even if only one of several people matches."""
    groups = defaultdict(list)
    parent = {key: key for key in rows}

    def root(k):
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    frames = [r for r in rows.values() if r["kind"] == "frame"]

    def describe(r):
        return _describe(sources[r["id"]], r, masks, cache)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for r, cards in zip(frames, pool.map(describe, frames)):
            for person, card in zip(r["people"], cards):
                left, top, right, bottom = person["box"]
                groups[person["outfit_id"]].append((r["id"], (right-left)/(bottom-top), card))

    for items in groups.values():
        if len(items) < 2:
            continue
        names, aspects, cards = zip(*items)
        aspects = np.asarray(aspects)
        pixels = np.stack(cards).astype(np.int16)
        mask = pixels[..., 3] >= 128
        colors = pixels[..., :3]
        fingerprints = []
        for rgb, alpha in zip(colors, mask):
            im = Image.fromarray(np.where(alpha[..., None], rgb, 127).astype("u1"))
            gray = np.asarray(im.convert("L").resize((13, 12), Image.Resampling.BILINEAR))
            fingerprints.append((gray[:, 1:] > gray[:, :-1]).ravel())
        bits = np.stack(fingerprints)
        for i, key in enumerate(names):
            close = np.abs(aspects[i] - aspects) <= .13 * np.maximum(aspects[i], aspects)
            close &= np.count_nonzero(bits[i] != bits, axis=1) <= 18
            for j in np.flatnonzero(close[:i]):
                if root(key) == root(names[j]):
                    continue
                shared = mask[i] & mask[j]
                if not shared.any() or shared.sum() < .89 * (mask[i] | mask[j]).sum():
                    continue
                if np.abs(colors[i] - colors[j])[shared].mean() <= 10:
                    parent[root(key)] = root(names[j])

    clusters = defaultdict(list)
    for key in rows:
        clusters[root(key)].append(key)
    changes = 0
    for keys in clusters.values():
        if len(keys) == 1:
            continue
        # A near duplicate of a reserved stress test must stay out of model fitting.
        if any(k in held for k in keys):
            for key in keys:
                if rows[key]["split"] == "train" and key not in held:
                    held[key] = "near duplicate of a held-out frame"
                    changes += 1
        splits = {rows[k]["split"] for k in keys}
        if len(splits) > 1:
            target = "test" if "test" in splits else "val"
            for key in keys:
                if rows[key]["split"] != target:
                    # Partial annotations must never turn into detector ground truth.
                    rows[key]["split"] = target
                    changes += 1
    return changes


def refresh_selection(selection, rows):
    """Retain curated tests and update person indices by box after a review edit."""
    for field in ("validation_pose_frames", "test_pose_frames", "train_replay"):
        selection[field] = [key for key in selection.get(field, []) if key in rows
                            and (field != "train_replay" or rows[key]["split"] == "train")]
    held = selection["exclude_from_fit"]
    selection["exclude_from_fit"] = {k: v for k, v in held.items() if k in rows}
    for field, split in (("train_pose_cutouts", "train"), ("test_camera_closeups", "test")):
        entries = []
        for entry in selection.get(field, []):
            frame = entry["frame"]
            row = rows.get(frame)
            if not row or row["split"] != split or (split == "train" and frame in held):
                continue
            for i, p in enumerate(row["people"]):
                if entry["box"] == p["box"]:
                    entries.append(dict(entry, person=i))
                    break
        selection[field] = entries
