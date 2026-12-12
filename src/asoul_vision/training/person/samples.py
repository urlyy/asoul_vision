"""Read reviewed instances and generate camera framing and mask composites in memory."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from asoul_vision.data import rgb, training_records

SIZE = 640


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Examples:
    def __init__(self, dataset, selection=None):
        self.root = Path(dataset)
        self.plan = json.loads(Path(selection or self.root / "splits/selection.json").read_text("utf8"))
        if digest(self.root / "annotations.jsonl") != self.plan["annotations_sha256"]:
            raise ValueError("annotations.jsonl does not match the supplied review manifest")
        # The partition lives in Git and its checkout can use LF or CRLF.
        partition = (self.root / "training-partition.json").read_bytes().replace(b"\r\n", b"\n")
        line_endings = (partition, partition.replace(b"\n", b"\r\n"))
        if not any(hashlib.sha256(text).hexdigest() == self.plan["partition_sha256"] for text in line_endings):
            raise ValueError("training-partition.json does not match the supplied review manifest")
        self.rows = {r["id"]: r for r in training_records(self.root)}
        self.excluded = set(self.plan["exclude_from_fit"])
        known = set(self.rows)
        for split in ("validation_pose_frames", "test_pose_frames"):
            if set(self.plan[split]) - self.excluded:
                raise ValueError(f"{split} leaks into training")
        if set(self.plan["validation_pose_frames"]) & set(self.plan["test_pose_frames"]):
            raise ValueError("Pose validation and test overlap")
        if self.excluded - known:
            raise ValueError("Review manifest refers to an unknown frame")
        for purpose, split in [("train_pose_cutouts", "train"), ("test_camera_closeups", "test")]:
            for entry in self.plan[purpose]:
                row = self.rows[entry["frame"]]
                if row["split"] != split or row["people"][entry["person"]]["box"] != entry["box"]:
                    raise ValueError(f"Stale reviewed person in {purpose}")
                if split == "train" and row["id"] in self.excluded:
                    raise ValueError("Training cutout overlaps held-out examples")

    def full_frames(self, split):
        return [
            r
            for r in self.rows.values()
            if r["split"] == split
            and r["kind"] == "frame"
            and r.get("annotation_scope") != "outfit_cards"
            and (split != "train" or r["id"] not in self.excluded)
        ]

    def mask(self, person):
        if person.get("mask_kind") != "silhouette" or not person.get("mask"):
            return None
        with Image.open(self.root / person["mask"]) as image:
            mask = np.asarray(image.convert("L"))
        x, y, r, b = person["box"]
        if mask.shape != (b - y, r - x):
            raise ValueError(f"Silhouette is not aligned with box: {person['mask']}")
        return mask

    def scene(self, row, crop=None):
        im = rgb(self.root / row["image"])
        truth = [p["box"] for p in row["people"]]
        if crop is None:
            return im, np.asarray(truth, np.float32).reshape(-1, 4)
        if len(truth) != 1:
            raise ValueError("Virtual upper-body cameras require fully annotated single-person frames")
        x, y, r, b = crop
        left, top, right, bottom = truth[0]
        left, top, right, bottom = max(x, left), max(y, top), min(r, right), min(b, bottom)
        mask = self.mask(row["people"][0])
        if mask is not None:
            bx, by = truth[0][:2]
            visible = mask[top - by : bottom - by, left - bx : right - bx] > 127
            if visible.any():
                h, w = np.nonzero(visible)
                right, bottom = left + int(w.max()) + 1, top + int(h.max()) + 1
                left, top = left + int(w.min()), top + int(h.min())
        return im[y:b, x:r], np.array([[left - x, top - y, right - x, bottom - y]], np.float32)


def upper_camera(row, fraction=None):
    """Move the camera edge across the torso of a non-truncated, upright person."""
    if len(row["people"]) != 1:
        return None
    x, y, r, b = row["people"][0]["box"]
    h, w = b - y, r - x
    if y < row["height"] * 0.01 or b > row["height"] * 0.985 or h < 1.7 * w or h < 100:
        return None
    if fraction is None:
        fraction = 0.48 + 0.12 * int(row["id"][:4], 16) / 65535
    end = round(y + fraction * h)
    top = max(0, round(y - 0.10 * h))
    width = min(row["width"], max(round((end - top) * 16 / 9), round(1.2 * w)))
    left = max(0, min(row["width"] - width, (x + r - width) // 2))
    return left, top, left + width, end


def resize_scene(im, boxes, canvas=None):
    h, w = im.shape[:2]
    scale = SIZE / max(h, w) if canvas is None else min(canvas[1] / w, canvas[0] / h)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    im = cv2.resize(im, (sw, sh), interpolation=cv2.INTER_LINEAR)
    height, width = canvas or (sh + -sh % 32, sw + -sw % 32)
    im = cv2.copyMakeBorder(im, 0, height - sh, 0, width - sw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return im, boxes * np.array([sw / w, sh / h, sw / w, sh / h], np.float32)


def scene_tile(im, boxes, rng):
    """Choose an unlabelled background region only on exhaustively annotated frames."""
    h, w = im.shape[:2]
    for scale in (0.45, 0.28, 0.14):
        tw, th = max(1, int(w * scale)), max(1, int(h * scale))
        for _ in range(10):
            x, y = rng.integers(w - tw + 1), rng.integers(h - th + 1)
            if all(
                x + tw <= left or x >= right or y + th <= top or y >= bottom
                for left, top, right, bottom in boxes
            ):
                return cv2.resize(im[y : y + th, x : x + tw], (SIZE, 360))
    return None


class PoseScenes:
    """Composite reviewed, complete silhouettes onto empty tiles of training backgrounds."""

    def __init__(self, examples, train, rng):
        self.cutouts, self.backgrounds = [], []
        for item in examples.plan["train_pose_cutouts"]:
            row = examples.rows[item["frame"]]
            p = row["people"][item["person"]]
            mask = examples.mask(p)
            if mask is None:
                raise ValueError("A reviewed pose requires a silhouette")
            x, y, r, b = p["box"]
            image = rgb(examples.root / row["image"])[y:b, x:r]
            if cv2.countNonZero((mask > 127).astype(np.uint8)) < 0.07 * mask.size:
                continue
            rgba = np.dstack([image, mask])
            scale = min(1.0, 600 / max(r - x, b - y))
            self.cutouts.append(
                cv2.resize(
                    rgba,
                    (max(1, round((r - x) * scale)), max(1, round((b - y) * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            )
        for index in rng.permutation(len(train)):
            im, boxes = examples.scene(train[index])
            tile = scene_tile(im, boxes, rng)
            if tile is not None:
                self.backgrounds.append(tile)
            if len(self.backgrounds) == 48:
                break
        if not self.cutouts or not self.backgrounds:
            raise ValueError("Empty pose examples or background pool")

    def scene(self, rng):
        background = self.backgrounds[rng.integers(len(self.backgrounds))].copy()
        h, w = background.shape[:2]
        masks = []
        for j in range(1 + int(rng.random() < 0.26)):
            rgba = self.cutouts[rng.integers(len(self.cutouts))]
            if rng.random() < 0.5:
                rgba = rgba[:, ::-1]
            sy, sx = rgba.shape[:2]
            scale = min(w * rng.uniform(0.24, 0.66) / sx, h * rng.uniform(0.35, 0.89) / sy)
            rw, rh = max(2, round(sx * scale)), max(2, round(sy * scale))
            rgba = cv2.resize(rgba, (rw, rh), interpolation=cv2.INTER_LINEAR)
            x, y = int(rng.integers(w - rw + 1)), int(rng.integers(h - rh + 1))
            if j:
                by, bx = np.nonzero(masks[0])
                x = int(np.clip(bx.mean() + rng.uniform(-0.5, 0.5) * rw - rw / 2, 0, w - rw))
                y = int(np.clip(by.mean() + rng.uniform(-0.3, 0.3) * rh - rh / 2, 0, h - rh))
            alpha = rgba[:, :, 3:4].astype(np.float32) / 255
            m = np.zeros((h, w), bool)
            m[y : y + rh, x : x + rw] = alpha[:, :, 0] > 0.5
            # Keep enough visible area to label both people in the overlapping case.
            if j and np.count_nonzero(masks[0] & ~m) < 0.45 * np.count_nonzero(masks[0]):
                break
            region = background[y : y + rh, x : x + rw]
            region[:] = np.rint(alpha * rgba[:, :, :3] + (1 - alpha) * region).astype(np.uint8)
            if j:
                masks[0] &= ~m
            masks.append(m)
        boxes = [cv2.boundingRect(m.astype(np.uint8)) for m in masks]
        return background, np.array([(x, y, x + rw, y + rh) for x, y, rw, rh in boxes], np.float32)


class SidewaysScenes:
    """Place a whole rotated person on the floor of an upright camera view from the same split."""

    def __init__(self, examples, rows, seed, limit=96):
        rng = np.random.default_rng(seed)
        self.cutouts, self.stages = [], []
        for index in rng.permutation(len(rows)):
            row = rows[index]
            if len(row["people"]) != 1 or row["width"] < row["height"]:
                continue
            person = row["people"][0]
            x, y, r, b = person["box"]
            mask = examples.mask(person) if upper_camera(row) and b - y > 2.4 * (r - x) else None
            gaps = [(0, x), (r, row["width"])]
            left, right = max(gaps, key=lambda pair: pair[1] - pair[0])
            want_stage = len(self.stages) < 60 and right - left > 0.35 * row["width"]
            want_mask = (
                len(self.cutouts) < limit
                and mask is not None
                and np.count_nonzero(mask > 127) > 0.18 * mask.size
            )
            if not (want_stage or want_mask):
                continue
            frame = rgb(examples.root / row["image"])
            if want_stage:
                # Preserve the complete floor-to-ceiling camera axis and exclude the labelled person.
                self.stages.append(cv2.resize(frame[:, left:right], (640, 360), interpolation=cv2.INTER_AREA))
            if want_mask:
                rgba = np.dstack((frame[y:b, x:r], mask))
                s = min(1.0, 540 / (b - y))
                self.cutouts.append(
                    cv2.resize(
                        rgba,
                        (max(1, round((r - x) * s)), max(1, round((b - y) * s))),
                        interpolation=cv2.INTER_AREA,
                    )
                )
            if len(self.cutouts) == limit and len(self.stages) == 60:
                break
        if not self.cutouts or not self.stages:
            raise ValueError("This split does not contain complete upright silhouettes and empty stage regions")

    def scene(self, rng, variant=None):
        background = self.stages[rng.integers(len(self.stages))].copy()
        index = rng.integers(len(self.cutouts)) if variant is None else variant % len(self.cutouts)
        rgba = np.rot90(self.cutouts[index], 1 if rng.random() < 0.5 else 3)
        h, w = background.shape[:2]
        fh, fw = rgba.shape[:2]
        scale = min(w * rng.uniform(0.19, 0.74) / fw, h * 0.39 / fh)
        rw, rh = max(2, round(fw * scale)), max(2, round(fh * scale))
        rgba = cv2.resize(rgba, (rw, rh), interpolation=cv2.INTER_LINEAR)
        x = int(rng.integers(w - rw + 1))
        y = int(rng.uniform(0.50, 1.0) * (h - rh))
        alpha = rgba[:, :, 3:4].astype(np.float32) / 255
        region = background[y : y + rh, x : x + rw]
        region[:] = np.rint(alpha * rgba[:, :, :3] + (1 - alpha) * region).astype(np.uint8)
        left, top, sw, sh = cv2.boundingRect((rgba[:, :, 3] > 127).astype(np.uint8))
        return background, np.array([[x + left, y + top, x + left + sw, y + top + sh]], np.float32)


def sideways_probes(examples, split):
    """Build the same 64 independently seeded evaluation scenes from the evaluation split only."""
    if split not in ("val", "test"):
        raise ValueError("Sideways probes require an evaluation split")
    if not hasattr(examples, "_sideways_probes"):
        examples._sideways_probes = {}
    if split not in examples._sideways_probes:
        seed = 70183 if split == "val" else 70043
        scenes = SidewaysScenes(examples, examples.full_frames(split), seed, limit=64)
        examples._sideways_probes[split] = [
            scenes.scene(np.random.default_rng(seed + i + 1), variant=i) for i in range(64)
        ]
    return examples._sideways_probes[split]
