"""Cache ViT-L features for pair_train. See pair_proposals for the evaluation inputs.

python -m asoul_vision.training.outfit.pair_features --backbone DIR --checkpoint readout/best.pt --output RUN
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from asoul_vision.data import rgb

from ..paths import parse_selection
from . import GRID, SIDE
from .data import background_box, digest, patch_mask, read_splits


def load_encoder(backbone, checkpoint):
    from .model import OutfitClassifier

    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    for name, key in (("config.json", "config_sha256"), ("model.safetensors", "backbone_sha256")):
        if digest(backbone / name) != ck[key]:
            raise ValueError(f"Backbone {name} does not match the selected checkpoint")
    model = OutfitClassifier(backbone, ck["pairs"])
    if len(model.encoder.layer) != 24:
        raise ValueError("Pair comparisons use block 20 of a ViT-L/16")
    state = model.state_dict()
    state.update(ck["state"])
    model.load_state_dict(state)
    return model.eval().requires_grad_(False), [list(it) for it in ck["pairs"]]


def encode(model, pixels):
    image = (pixels.permute(0, 3, 1, 2).float() / 255 - model.mean) / model.std
    tokens = model.encoder.embeddings(image)
    pos = model.cos.to(tokens.dtype), model.sin.to(tokens.dtype)
    for i, block in enumerate(model.encoder.layer):
        tokens = block(tokens, position_embeddings=pos)
        if i == 19:
            mid = F.layer_norm(tokens[:, model.first_patch :].float(), (1024,))
    out = model.encoder.norm(tokens)
    logits, foreground = model.classify(out[:, 0], out[:, model.first_patch :])
    return mid, foreground.float(), logits.float()


def crop(path, box):
    im = rgb(path)
    if box is not None:
        x, y, right, bottom = box
        im = im[y:bottom, x:right]
    return cv2.resize(im, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def training_views(dataset, rows, pairs):
    """Keep one original per person and augment rare views on training-only backgrounds."""
    ids = {tuple(pair): i for i, pair in enumerate(pairs)}
    counts = Counter(p["outfit_id"] for r in rows for p in r["people"])
    tiles = []
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Non-training row in comparison support set")
        if row["kind"] == "frame" and row.get("annotation_scope") != "outfit_cards" and len(tiles) < 96:
            box = background_box(row)
            if box:
                tiles.append(crop(dataset / row["image"], box))
    views = []
    origin = 0
    for row in rows:
        for p in row["people"]:
            n = counts[p["outfit_id"]]
            repeats = 1 + int(n <= 24) + 2 * int(n <= 10) + 2 * int(n <= 5)
            for k in range(repeats):
                views.append((origin, k, row, p, ids[p["member"], p["outfit_id"]]))
            origin += 1

    def render(item):
        index, k, row, p, _ = item
        if not k:
            return crop(dataset / row["image"], p["box"])
        rng = np.random.default_rng([1212, index, k])
        x, y, right, bottom = p["box"]
        image = rgb(dataset / row["image"])
        target = image[y:bottom, x:right]
        if tiles and k != 2:
            alpha = patch_mask(dataset, p["mask"], p["box"], image.shape[1::-1], SIDE)
            alpha = cv2.resize(alpha, target.shape[1::-1], interpolation=cv2.INTER_LINEAR)[:, :, None] / 255.0
            tile = cv2.resize(tiles[rng.integers(len(tiles))], target.shape[1::-1])
            target = (target * alpha + tile * (1 - alpha)).round().astype(np.uint8)
        h, w = target.shape[:2]
        # Keep most of the outfit visible. Only a small fraction of either side is clipped.
        left, top, trim, foot = rng.uniform([0, 0, 0, 0], [0.1, 0.10, 0.1, 0.2])
        target = target[
            int(h * top) : max(1, round(h * (1 - foot))), int(w * left) : max(1, round(w * (1 - trim)))
        ]
        if k % 2:
            target = target[:, ::-1]
        side = int(rng.integers(72, SIDE + 1))
        target = cv2.resize(target, (side, side), interpolation=cv2.INTER_AREA)
        target = cv2.convertScaleAbs(target, alpha=rng.uniform(0.88, 1.12))
        return cv2.resize(target, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)

    meta = dict(
        origin=np.array([v[0] for v in views]),
        y=np.array([v[4] for v in views]),
        first=np.array([v[1] == 0 for v in views]),
    )
    return views, render, meta


def evaluation_views(proposals, pairs, split, selection):
    with np.load(proposals / f"{split}-boxes.npz") as data:
        if str(data.get("split")) != split or str(data.get("selection")) != selection:
            raise ValueError("Proposal split or reviewed selection changed. Rebuild pair_proposals.")
        if data["pairs"].tolist() != pairs:
            raise ValueError("Candidate classes do not match the ViT-L checkpoint")
        meta = {k: data[k] for k in ("y", "bg", "total", "b", "l", "review")}
        views = [
            (path, box if box[0] >= 0 else None)
            for path, box, active in zip(data["path"], data["box"], data["review"], strict=True)
            if active
        ]
    return views, lambda it: crop(*it), meta


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    train, _ = read_splits(args.dataset, args.selection)
    selection = digest(args.selection)
    checkpoint = digest(args.checkpoint)
    source = args.proposals or args.output
    recipe = json.loads((source / "proposals.json").read_text("utf8"))
    if selection != recipe["selection"] or checkpoint != recipe["inputs"]["checkpoint"]:
        raise ValueError("The comparison proposals and dataset or readout do not match")
    index = args.output / "features.json"
    index.unlink(missing_ok=True)
    files = {}
    for split in args.split:
        if split != "train" and recipe["boxes"].get(split) != digest(source / f"{split}-boxes.npz"):
            raise ValueError(f"Unverified proposals for {split}")
    model, pairs = load_encoder(args.backbone, args.checkpoint)
    model.to(args.device)
    for split in args.split:
        if split == "train":
            views, render, metadata = training_views(args.dataset, train, pairs)
        else:
            views, render, metadata = evaluation_views(args.proposals or args.output, pairs, split, selection)
        count = len(views)
        patches = np.lib.format.open_memmap(
            args.output / f"{split}-patch.npy", mode="w+", dtype=np.float16, shape=(count, GRID * GRID, 1024)
        )
        fg, scores = [], []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, count, 512):
                batch = list(pool.map(render, views[start : start + 512]))
                for i in range(0, len(batch), args.batch):
                    pixels = torch.from_numpy(np.stack(batch[i : i + args.batch])).to(args.device)
                    with torch.autocast(
                        args.device,
                        dtype=torch.bfloat16,
                        enabled=args.device == "cuda" and torch.cuda.is_bf16_supported(),
                    ):
                        x, m, logits = encode(model, pixels)
                    patches[start + i : start + i + len(x)] = x.half().cpu().numpy()
                    fg.append(m.cpu().numpy())
                    scores.append(logits.cpu().numpy())
                print(split, start + len(batch), "/", count, flush=True)
        patches.flush()
        del patches
        masks = np.concatenate(fg) if fg else np.empty((0, GRID * GRID), dtype=np.float32)
        logits = np.concatenate(scores) if scores else np.empty((0, len(pairs)), dtype=np.float32)
        np.savez(
            args.output / f"{split}-meta.npz",
            fg=masks,
            logits=logits,
            pairs=np.array(pairs),
            checkpoint=checkpoint,
            selection=selection,
            split=split,
            **metadata,
        )
        for suffix in ("meta.npz", "patch.npy"):
            name = f"{split}-{suffix}"
            files[name] = digest(args.output / name)
    index.write_text(json.dumps(dict(recipe=recipe, files=files, splits=args.split), indent=2), "utf8")
    if args.device == "cuda":
        print("Peak reserved MiB", torch.cuda.max_memory_reserved() / 2**20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--proposals", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--split", nargs="+", choices=("train", "val", "test", "external"), default=["train", "val"]
    )
    run(parse_selection(parser))
