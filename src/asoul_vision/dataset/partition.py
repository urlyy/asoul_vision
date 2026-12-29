"""Keep visually matching cards together. Recording identifiers never affect this decision."""
from collections import Counter, defaultdict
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


def foreground_groups(rows, sources, masks, cache: Path | None = None):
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
    return list(clusters.values())


def assign_splits(rows, clusters, fresh, held):
    """Freeze existing frames and allocate only independent new groups."""
    candidates = {}
    counts = {s: Counter() for s in ("train", "val", "test")}
    independent = Counter()
    for keys in clusters:
        fixed = {rows[k]["split"] for k in keys if k not in fresh}
        if len(fixed) > 1:
            raise ValueError(f"近重复画面跨越已冻结的划分，请复核：{sorted(keys)[:5]}")
        split = next(iter(fixed), "train")
        if split == "train" and any(k in held for k in keys):
            for k in keys:
                held.setdefault(k, "near duplicate of a held-out frame")
        labels = Counter()
        for key in keys:
            row = rows[key]
            row["split"] = split
            if row["kind"] == "frame" and key not in held:
                labels.update(p["outfit_id"] for p in row["people"])
        counts[split].update(labels)
        independent.update(labels.keys())
        if labels and not fixed:
            candidates[tuple(sorted(keys))] = labels

    # Balance instances per outfit, but never spend the last independent
    # training group. Prefer fully annotated frames for detector evaluation.
    total = counts["train"] + counts["val"] + counts["test"]
    targets = {k: max(1, (n + 5) // 10) for k, n in total.items() if independent[k] >= 3}
    remaining = counts["train"]
    # A label-only objective favours six-person scenes over close-ups.
    sizes = {keys: Counter(len(rows[k]["people"]) for k in keys) for keys in candidates}
    totals = Counter(len(rows[k]["people"]) for keys in candidates for k in keys)
    frames = {"val": Counter(), "test": Counter()}
    for complete in (True, False):
        pool = {keys: labels for keys, labels in candidates.items()
                if all(rows[k].get("annotation_scope") != "outfit_cards" for k in keys) == complete}
        while pool:
            best = None
            for keys, labels in pool.items():
                if any(k not in targets or remaining[k] <= n for k, n in labels.items()):
                    continue
                for split in ("val", "test"):
                    # Reduction in squared per-class error, normalized so small
                    # outfits cannot be crowded out by common multi-person scenes.
                    gain = sum(n * (2 * (targets[k] - counts[split][k]) - n) / targets[k]
                               for k, n in labels.items())
                    missing = sum(counts[split][k] == 0 for k in labels)
                    if not missing and gain <= 0:
                        continue
                    excess = sum(max(0, frames[split][n] + num - totals[n] / 10)
                                 for n, num in sizes[keys].items())
                    rank = (-missing, excess, -gain, split == "test", keys)
                    if best is None or rank < best[0]:
                        best = rank, keys, split
            if best is None:
                break
            _, keys, split = best
            labels = pool.pop(keys)
            frames[split].update(sizes[keys])
            remaining.subtract(labels)
            counts[split].update(labels)
            for key in keys:
                rows[key]["split"] = split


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
