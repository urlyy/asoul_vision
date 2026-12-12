"""Small-person rehearsal using reviewed full stages and foreground silhouettes."""

import cv2
import numpy as np

from .samples import resize_scene


def crowd_order(rows, seed):
    """Retain the natural size distribution of groups and replay small people."""
    rng = np.random.default_rng(seed)
    groups, solos, small = [], [], []
    for i, row in enumerate(rows):
        people = row["people"]
        if len(people) > 1:
            groups.append(i)
            if any(p["box"][3] - p["box"][1] <= 0.5 * row["height"] for p in people):
                small.append(i)
        else:
            solos.append(i)
    if not small:
        raise ValueError("Crowd training needs full training frames with small people in a group")
    anchors = list(rng.permutation(solos)[: len(groups) // 4])
    return [(i, "full") for i in groups + small + anchors] + [(0, "crowd")] * (len(groups) // 2)


def crowd_scene(background, cutouts, rng):
    """Place 3–5 people at similar depths. Label only their still-visible pixels."""
    image = background.copy()
    h, w = image.shape[:2]
    count = int(rng.integers(3, 6))
    height = rng.uniform(0.17, 0.55) * h
    floor = rng.uniform(0.65, 0.99) * h
    spacing = min(w / count, height * rng.uniform(0.34, 0.9))
    first = rng.uniform(0, w - spacing * count) + 0.5 * spacing
    masks = []
    for j in rng.permutation(count):
        rgba = cutouts[rng.integers(len(cutouts))]
        if rng.random() < 0.5:
            rgba = rgba[:, ::-1]
        ph, pw = rgba.shape[:2]
        rh = int(np.clip(round(height * rng.uniform(0.85, 1.15)), 2, h))
        rw = int(np.clip(round(pw * rh / ph), 2, w))
        x = int(np.clip(round(first + j * spacing - rw / 2), 0, w - rw))
        y = int(np.clip(round(floor + rng.uniform(-0.1, 0.1) * rh - rh), 0, h - rh))
        rgba = cv2.resize(rgba, (rw, rh), interpolation=cv2.INTER_AREA)
        mask = np.zeros((h, w), dtype=bool)
        mask[y : y + rh, x : x + rw] = rgba[..., 3] > 127
        if not mask.any() or any(np.count_nonzero(old & ~mask) < 0.6 * old.sum() for old in masks):
            continue
        alpha = rgba[..., 3:4].astype(np.float32) / 255
        region = image[y : y + rh, x : x + rw]
        region[:] = np.rint(alpha * rgba[..., :3] + (1 - alpha) * region).astype(np.uint8)
        for old in masks:
            old &= ~mask
        masks.append(mask)
    if not masks:
        raise ValueError("No visible foreground in crowd cutouts")
    rects = [cv2.boundingRect(mask.astype(np.uint8)) for mask in masks]
    boxes = np.array([(x, y, x + rw, y + rh) for x, y, rw, rh in rects], np.float32)
    return resize_scene(image, boxes, (384, 640))
