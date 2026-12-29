"""Adapt the outfit readout to complete person proposals from the newly trained detector."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from asoul_vision.data import rgb
from asoul_vision.detector import PersonDetector

from ..paths import parse_selection
from . import SIDE
from .calibrate import choose_threshold, detected_labels
from .data import background_box, digest, read_splits
from .model import OutfitClassifier


def collect(rows, dataset, classes, detector, net, device, training, pose_people):
    features, examples, labels, tiles, pose = [], [], [], [], []

    def flush():
        if examples:
            pixels = torch.from_numpy(np.stack(examples)).to(device)
            with (
                torch.no_grad(),
                torch.autocast(
                    device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
                ),
            ):
                values, _ = net.pool(*net.encode(pixels))
            features.append(values.float())
            examples.clear()

    def add(image, box, label, *, tile=False, difficult=False, turns=0):
        x, y, r, b = box
        crop = cv2.resize(image[y:b, x:r], (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        examples.append(np.rot90(crop, turns))
        labels.append(label)
        pose.append(difficult)
        tiles.append(tile)
        if len(examples) == 32:
            flush()

    for row in rows:
        image = rgb(dataset / row["image"])
        full = row["kind"] == "frame" and row.get("annotation_scope") != "outfit_cards"
        people = row["people"]
        if training:
            for i, person in enumerate(people):
                box = person["box"]
                label = classes[person["member"], person["outfit_id"]]
                difficult = (row["id"], i) in pose_people or box[2] - box[0] > 1.35 * (box[3] - box[1])
                for k in (0, 1, 3):
                    add(image, box, label, difficult=difficult, turns=k)
        if full:
            boxes = [b for b, _ in detector.boxes(image)]
            for box, label in zip(boxes, detected_labels(boxes, people, classes)):
                # Part proposals and unlabelled alternatives have no positive training target.
                if not training or label >= 0:
                    add(image, box, label)
            tile = background_box(row)
            if tile:
                add(image, tile, -1, tile=True)
    flush()
    return torch.cat(features), np.array(labels), np.array(tiles), np.array(pose)


def fit(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train, val = read_splits(args.dataset, args.selection)
    training = args.checkpoint.parent / "training.json"
    if training.exists() and json.loads(training.read_text("utf8"))["selection_sha256"] != digest(args.selection):
        raise ValueError("The data selection changed during training. Start a new run before fitting the readout.")
    ck = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if ck["backbone_sha256"] != digest(args.backbone / "model.safetensors") or ck["config_sha256"] != digest(
        args.backbone / "config.json"
    ):
        raise ValueError("The checkpoint requires the same backbone as the initial outfit run")
    net = OutfitClassifier(args.backbone, ck["pairs"])
    base = net.state_dict()
    base.update(ck["state"])
    net.load_state_dict(base)
    net.to(device).eval().requires_grad_(False)
    detector = PersonDetector(str(args.detector.resolve()), size=640)
    detector.threshold = 0.5
    classes = {tuple(p): i for i, p in enumerate(ck["pairs"])}
    plan = json.loads(args.selection.read_text("utf8"))
    poses = {(p["frame"], p["person"]) for p in plan["train_pose_cutouts"]}
    x, y, tile, rare_pose = collect(train, args.dataset, classes, detector, net, device, True, poses)
    v, vy, vt, _ = collect(val, args.dataset, classes, detector, net, device, False, poses)
    total = sum(len(row["people"]) for row in val)
    head = net.head
    with torch.no_grad():
        reference = torch.cat([head(batch) for batch in x.split(256)])

    def score():
        with torch.no_grad():
            scores = torch.cat([head(batch) for batch in v.split(256)]).cpu().numpy()
        return choose_threshold(scores, vy, vt, total, 0.018)

    original = score()
    report = dict(
        checkpoint_sha256=digest(args.checkpoint),
        detector_sha256=digest(args.detector),
        selection_sha256=digest(args.selection),
        seed=args.seed,
        base=original,
        selected_epoch=0,
        positives=int((y >= 0).sum()),
        background_tiles=int(tile.sum()),
        pose_views=int(rare_pose.sum()),
        validation_people=total,
        history=[],
    )
    weights = np.where(rare_pose, 3.0, 1.0)
    valid = torch.as_tensor(np.flatnonzero(y >= 0), device=device)
    negatives = torch.as_tensor(np.flatnonzero(tile), device=device)
    probs = torch.as_tensor(weights[y >= 0], device=device, dtype=torch.float32)
    yy = torch.as_tensor(y, device=device)
    opt = torch.optim.AdamW(head.requires_grad_(True).parameters(), lr=0.000055, weight_decay=0.02)
    best = original["f1"]
    print(
        "Readout training", report["positives"], "positive views and", len(negatives), "empty tiles", flush=True
    )
    for epoch in range(1, 6):
        head.train()
        order = torch.cat([valid, valid[torch.multinomial(probs, len(valid) // 4, replacement=True)]])
        for ids in order[torch.randperm(len(order), device=device)].split(96):
            logits = head(x[ids])
            loss = F.cross_entropy(logits, yy[ids])
            loss += 2 * F.kl_div(
                (logits / 2).log_softmax(1), (reference[ids] / 2).softmax(1), reduction="batchmean"
            )
            if len(negatives):
                bg = negatives[torch.randint(len(negatives), (16,), device=device)]
                loss += 0.15 * F.softplus(head(x[bg]).amax(1) - 1.0).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        quality = score()
        report["history"].append(dict(epoch=epoch, **quality))
        print(epoch, quality, flush=True)
        if quality["f1"] > best:
            best = quality["f1"]
            report["selected_epoch"] = epoch
            ck["state"].update({"head." + k: p.detach().cpu().clone() for k, p in head.state_dict().items()})
    args.output.mkdir(parents=True, exist_ok=True)
    ck["readout_epoch"] = report["selected_epoch"]
    tmp = args.output / "best.tmp"
    torch.save(ck, tmp)
    tmp.replace(args.output / "best.pt")
    (args.output / "readout.json").write_text(json.dumps(report, indent=2), "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1127)
    fit(parse_selection(parser))
