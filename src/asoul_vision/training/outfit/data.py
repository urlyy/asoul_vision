"""Deterministic training inputs made from the reviewed annotation and partition."""

import hashlib
import json

import cv2
import numpy as np
from PIL import Image

from asoul_vision.data import rgb, training_records
from asoul_vision.tracking import iou

from . import GRID, SIDE


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def background_box(row):
    """Choose an empty tile on a deterministic subset of fully annotated frames."""
    key = int(row["id"][:8], 16)
    if key % 8:
        return None
    w, h = row["width"], row["height"]
    width, height = max(1, w // 7), max(1, h // 3)
    candidates = [
        (x, y, x + width, y + height)
        for x in (0, (w - width) // 2, w - width)
        for y in (0, (h - height) // 2, h - height)
    ]
    for step in range(len(candidates)):
        box = candidates[(key // 8 + step) % len(candidates)]
        if all(iou(box, p["box"]) == 0 for p in row["people"]):
            return box
    return None


def read_splits(dataset, selection):
    plan = json.loads(selection.read_text("utf8"))
    partition = dataset / "training-partition.json"
    for path, key in ((partition, "partition_sha256"), (dataset / "annotations.jsonl", "annotations_sha256")):
        if digest(path) != plan[key]:
            raise ValueError(f"{path} differs from the reviewed selection {selection}")
    rows = list(training_records(dataset, partition))
    train = [r for r in rows if r["split"] == "train" and r["id"] not in plan["exclude_from_fit"]]
    validation = [
        r
        for r in rows
        if r["split"] == "val" and r["kind"] == "frame" and r.get("annotation_scope") != "outfit_cards"
    ]
    return train, validation


def patch_mask(dataset, name, box, image_size, side=GRID):
    with Image.open(dataset / name) as source:
        source = source.convert("L")
        if source.size == image_size:
            source = source.crop(box)
        elif source.size != (box[2] - box[0], box[3] - box[1]):
            raise ValueError(f"Mask {name} has unexpected dimensions {source.size} for {box}")
        return np.asarray(source.resize((side, side), Image.Resampling.BOX))


def training_inputs(dataset, rows, classes, seed, *, training, scene_augment=False):
    count = sum(len(row["people"]) for row in rows)
    pixels = np.empty((count, SIDE, SIDE, 3), np.uint8)
    labels = np.empty(count, np.int64)
    rng = np.random.default_rng(seed)
    if training:
        compressed = np.empty_like(pixels)
        masks = np.empty((count, GRID, GRID), np.uint8)
        regions = np.empty_like(masks)
        if scene_augment:
            silhouettes = np.empty((count, SIDE, SIDE), np.uint8)
            backgrounds = []
    index = 0
    yy, xx = np.mgrid[:GRID, :GRID] + 0.5
    for row in rows:
        image = rgb(dataset / row["image"])
        if (
            training
            and scene_augment
            and len(backgrounds) < 96
            and row["kind"] == "frame"
            and row.get("annotation_scope") != "outfit_cards"
        ):
            tile = background_box(row)
            if tile:
                x, y, r, b = tile
                backgrounds.append(cv2.resize(image[y:b, x:r], (64, 64), interpolation=cv2.INTER_AREA))
        for person in row["people"]:
            box = person["box"]
            x, y, r, b = box
            crop = cv2.resize(image[y:b, x:r], (SIDE, SIDE), interpolation=cv2.INTER_AREA)
            pixels[index] = crop
            labels[index] = classes.get((person["member"], person["outfit_id"]), -1)
            if training:
                side = int(rng.integers(48, 129))
                quality = int(rng.integers(35, 81))
                small = cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)
                ok, jpeg = cv2.imencode(".jpg", small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
                if not ok:
                    raise RuntimeError("Could not encode training JPEG")
                decoded = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[:, :, ::-1]
                compressed[index] = cv2.resize(decoded, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
                size = (image.shape[1], image.shape[0])
                if scene_augment:
                    silhouettes[index] = patch_mask(dataset, person["mask"], box, size, SIDE)
                    masks[index] = cv2.resize(silhouettes[index], (GRID, GRID), interpolation=cv2.INTER_AREA)
                else:
                    masks[index] = patch_mask(dataset, person["mask"], box, size)
                if person.get("clothing_mask"):
                    regions[index] = patch_mask(dataset, person["clothing_mask"], box, size)
                elif person.get("roi"):
                    left, top, right, bottom = person["roi"]
                    px, py = x + xx * (r - x) / GRID, y + yy * (b - y) / GRID
                    regions[index] = masks[index] * ((left <= px) & (px < right) & (top <= py) & (py < bottom))
                else:
                    regions[index].fill(0)
            index += 1
    if training and scene_augment:
        if not backgrounds:
            raise ValueError("No empty background tiles available in the complete training scenes")
        return pixels, labels, compressed, masks, regions, silhouettes, np.stack(backgrounds)
    return (pixels, labels, compressed, masks, regions) if training else (pixels, labels)
