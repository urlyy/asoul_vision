"""Train YOLO26 on matched full-frame/half-frame examples; choose a checkpoint on validation."""

import argparse
import json
import math
import os
import platform
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import torch
import ultralytics
from torch import nn
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.utils.torch_utils import ModelEMA

from asoul_vision.assets import digest, write_json
from asoul_vision.detector import PersonDetector

from ..paths import parse_selection
from .crowds import crowd_order, crowd_scene
from .evaluate import area, evaluate, intersection, selection_score
from .export import export_detector
from .samples import (
    Examples,
    PoseScenes,
    SidewaysScenes,
    resize_scene,
    upper_camera,
)

RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
OFFICIAL_HASHES = {
    "n": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
    "s": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    "m": "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7",
}


def initial_weights(args):
    if args.initial:
        return args.initial.resolve()
    cache = args.output / "initial" / f"yolo26{args.size}.pt"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        with (
            urlopen(f"{RELEASE}/{cache.name}", timeout=90) as remote,
            tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".part", delete=False) as local,
        ):
            while chunk := remote.read(1024 * 1024):
                local.write(chunk)
        temporary = Path(local.name)
        if digest(temporary) != OFFICIAL_HASHES[args.size]:
            raise ValueError(f"Unexpected official checkpoint checksum at {temporary}")
        temporary.replace(cache)
    if digest(cache) != OFFICIAL_HASHES[args.size]:
        raise ValueError(f"Invalid detector initialization at {cache}")
    return cache


def person_model(path, epochs):
    net = YOLO(str(path)).model.float()
    person = next((i for i, n in net.names.items() if n == "person"), None)
    head = net.model[-1]
    if person is None or getattr(head, "one2one_cv2", None) is None:
        raise ValueError("Use an unfused dual-head YOLO26 checkpoint containing the person class")
    if head.nc > 1:
        # Preserve the pretrained feature channels; select the original COCO person logit.
        for branches in (head.cv3, head.one2one_cv3):
            for classifiers in branches:
                old = classifiers[-1]
                if old.kernel_size != (1, 1):
                    raise ValueError("Unexpected classification projection")
                new = nn.Conv2d(old.in_channels, 1, 1, bias=True)
                with torch.no_grad():
                    new.weight.copy_(old.weight[person : person + 1])
                    new.bias.copy_(old.bias[person : person + 1])
                classifiers[-1] = new
    head.nc = net.nc = net.yaml["nc"] = 1
    head.no = 4 * head.reg_max + 1
    head.end2end = False
    net.names = {0: "person"}
    net.args = get_cfg(overrides={"epochs": epochs, "imgsz": 640, "task": "detect"})
    net.criterion = None
    net.requires_grad_(True)
    return net


class EagerSession:
    def __init__(self, net, branch, device):
        self.model = deepcopy(net).float().eval()
        self.device = device
        head = self.model.model[-1]
        head.end2end, head.xyxy = False, False
        if branch == "one2one":
            head.cv2, head.cv3 = head.one2one_cv2, head.one2one_cv3
        head.one2one_cv2 = head.one2one_cv3 = None
        head.export, head.format, head.dynamic = True, "onnx", True
        self.model.fuse(verbose=False)

    @torch.inference_mode()
    def run(self, _, inputs):
        image = torch.from_numpy(inputs["images"]).to(self.device)
        return [self.model(image).cpu().numpy()]


class EagerDetector(PersonDetector):
    def __init__(self, net, branch, device):
        self.model = EagerSession(net, branch, device)
        self.size, self.threshold, self._last_detection = 640, 0.5, None


class TrainingImages:
    def __init__(
        self, data, seed, limit, context_manifest=None, sideways=False, *, crowds=False, closeup_repeats=0
    ):
        if closeup_repeats < 0 or (closeup_repeats and crowds):
            raise ValueError("Closeup repeats require the normal detector sampler and a nonnegative count")
        self.data = data
        self.context = context_manifest is not None
        self.rows = data.full_frames("train")
        reviewed = set()
        if self.context:
            manifest = json.loads(context_manifest.read_text("utf8"))
            for example in manifest["train_reviewed_full_frames"]:
                row = data.rows[example["frame"]]
                if (
                    row["split"] != "train"
                    or row["id"] in data.excluded
                    or example["boxes"] != [person["box"] for person in row["people"]]
                ):
                    raise ValueError(f"Invalid full-scene review for {row['id']}")
                reviewed.add(row["id"])
            existing = {row["id"] for row in self.rows}
            self.rows.extend(data.rows[rid] for rid in sorted(reviewed - existing))
        if limit:
            order = np.random.default_rng(seed).permutation(len(self.rows))
            self.rows = [self.rows[k] for k in order[:limit]]
        self.crowds = None
        if crowds:
            self.poses = self.sideways = None
            self.order = crowd_order(self.rows, seed)
            self.crowds = SidewaysScenes(data, self.rows, seed + 79)
            return
        self.poses = PoseScenes(data, self.rows, np.random.default_rng(seed))
        self.sideways = SidewaysScenes(data, self.rows, seed + 73) if sideways else None
        replay = set(data.plan["train_replay"])
        self.order = [(i, "full") for i in range(len(self.rows))]
        self.order += [(i, "half") for i, row in enumerate(self.rows) if upper_camera(row)]
        self.order += [(i, "full") for i, row in enumerate(self.rows) if row["id"] in replay for _ in range(3)]
        self.order += [(0, "pose")] * max(1, round(0.18 * len(self.rows)))
        if self.sideways:
            self.order += [(0, "sideways")] * max(1, round(0.38 * len(self.rows)))
        if self.context:
            for i, row in enumerate(self.rows):
                boxes = [person["box"] for person in row["people"]]
                overlaps = any(
                    intersection(a, b) >= 0.15 * min(area(a), area(b))
                    for j, a in enumerate(boxes)
                    for b in boxes[j + 1 :]
                )
                small = len(boxes) >= 2 and any(area(b) < 0.013 * row["width"] * row["height"] for b in boxes)
                repeats = 7 if row["id"] in reviewed else 4 if overlaps else 2 if small else 0
                self.order.extend([(i, "full")] * repeats)

        if closeup_repeats:
            close = [
                (i, "closeup")
                for i, row in enumerate(self.rows)
                if upper_camera(row) and row["people"][0].get("mask_kind") == "silhouette"
            ]
            self.order.extend(close * closeup_repeats)

    def render(self, request):
        (index, view), seed = request
        rng = np.random.default_rng(seed)
        if view == "closeup":
            row = self.rows[index]
            fraction = rng.uniform(0.18, 0.30) if seed % 2 else rng.uniform(0.30, 0.46)
            left, top, right, bottom = upper_camera(row, fraction)
            width = right - left
            left = int(np.clip(left + rng.uniform(-0.13, 0.13) * width, 0, row["width"] - width))
            image, boxes = self.data.scene(row, (left, top, left + width, bottom))
            return resize_scene(image, boxes, (384, 640))
        if view == "crowd":
            stages = self.crowds.stages
            return crowd_scene(stages[rng.integers(len(stages))], self.crowds.cutouts, rng)
        if view == "sideways":
            image, boxes = self.sideways.scene(rng)
        elif view == "pose":
            image, boxes = self.poses.scene(rng)
        else:
            row = self.rows[index]
            camera = upper_camera(row, rng.uniform(0.42, 0.72)) if view == "half" else None
            image, boxes = self.data.scene(row, camera)
        if self.context and rng.random() < 0.38:
            # Show the whole labelled scene at different scales and positions. No instance is cut off.
            scale = rng.uniform(0.51, 0.97)
            height, width = round(384 * scale), round(640 * scale)
            image, boxes = resize_scene(image, boxes, (height, width))
            top, left = rng.integers(385 - height), rng.integers(641 - width)
            image = cv2.copyMakeBorder(
                image,
                top,
                384 - height - top,
                left,
                640 - width - left,
                cv2.BORDER_CONSTANT,
                value=(114, 114, 114),
            )
            boxes += np.array((left, top, left, top), dtype=np.float32)
        else:
            image, boxes = resize_scene(image, boxes, (384, 640))
        if rng.random() < 0.5:
            image = image[:, ::-1]
            boxes[:, [0, 2]] = image.shape[1] - boxes[:, [2, 0]]
        if rng.random() < 0.35:
            image = np.clip(
                image.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-8, 8), 0, 255
            ).astype(np.uint8)
        return image, boxes


def pack(items, turns, device):
    images, targets, indices = [], [], []
    for i, (im, boxes) in enumerate(items):
        h, w = im.shape[:2]
        xy = (boxes[:, :2] + boxes[:, 2:]) / (2 * np.array([w, h]))
        wh = (boxes[:, 2:] - boxes[:, :2]) / np.array([w, h])
        if turns:
            x, y = xy.T
            xy = np.stack((y, 1 - x) if turns == 1 else (1 - y, x), axis=1)
            wh = wh[:, ::-1]
            im = np.rot90(im, turns)
        images.append(im.transpose(2, 0, 1))
        targets.append(np.column_stack((xy, wh)))
        indices.extend([i] * len(boxes))
    tensor = torch.from_numpy(np.stack(images)).to(device).float() / 255
    batch = dict(
        batch_idx=torch.tensor(indices, device=device),
        cls=torch.zeros((len(indices), 1), device=device),
        bboxes=torch.from_numpy(np.concatenate(targets).astype(np.float32)).to(device),
    )
    return tensor, batch


def save_model(path, ema, epoch, metrics):
    model = deepcopy(ema).cpu().half()
    model.args = vars(model.args).copy()
    temporary = path.with_suffix(".tmp")
    torch.save(
        dict(
            model=model,
            epoch=epoch,
            train_metrics=metrics,
            train_args=dict(task="detect", imgsz=640),
            version=ultralytics.__version__,
        ),
        temporary,
    )
    temporary.replace(path)


def train(args):
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "training.json").exists():
        raise ValueError("Choose a new output directory; it already contains a training run")
    if (
        min(args.epochs, args.batch, args.threads, args.val_stride) < 1
        or args.train_limit < 0
        or args.positive_weight <= 0
        or args.micro_batch < 0
        or args.micro_batch > args.batch
    ):
        raise ValueError("Invalid training dimensions")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    weights = initial_weights(args)
    data = Examples(args.dataset, args.selection)
    device = torch.device(args.device)
    model = person_model(weights, args.epochs).to(device)
    if model.yaml.get("scale") and model.yaml["scale"] != args.size:
        raise ValueError(f"Requested YOLO26{args.size} but the checkpoint declares scale {model.yaml['scale']}")
    ema = ModelEMA(model, decay=0.985, tau=200)
    criterion = model.init_criterion()
    if args.positive_weight != 1.0:
        criterion.one2one.bce = nn.BCEWithLogitsLoss(
            reduction="none", pos_weight=torch.tensor([args.positive_weight], device=device)
        )
    crowds = getattr(args, "crowds", False)
    sampler = TrainingImages(
        data,
        args.seed,
        args.train_limit,
        args.context_manifest,
        args.sideways,
        crowds=crowds,
        closeup_repeats=args.closeup_repeats,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0005)
    rng = np.random.default_rng(args.seed)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    report = dict(
        seed=args.seed,
        initial_sha256=digest(weights),
        official_url=f"{RELEASE}/yolo26{args.size}.pt",
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        annotations_sha256=data.plan["annotations_sha256"],
        partition_sha256=data.plan["partition_sha256"],
        selection_sha256=digest(args.selection),
        views_per_epoch=len(sampler.order),
        context_manifest_sha256=digest(args.context_manifest) if args.context_manifest else None,
        sideways_masks=len(sampler.sideways.cutouts) if sampler.sideways else 0,
        crowd_masks=len(sampler.crowds.cutouts) if sampler.crowds else 0,
        training_frames=len(sampler.rows),
        pose_masks=len(sampler.poses.cutouts) if sampler.poses else 0,
        versions=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            ultralytics=ultralytics.__version__,
            opencv=cv2.__version__,
            numpy=np.__version__,
        ),
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        history=[],
    )
    print(json.dumps({k: v for k, v in report.items() if k != "history"}), flush=True)
    write_json(args.output / "training.json", report)
    best = -math.inf
    start = time.perf_counter()
    with ThreadPoolExecutor(args.threads) as loader:
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(len(sampler.order))
            losses = torch.zeros(3, device=device)
            steps = 0
            for pos in range(0, len(order), args.batch):
                indexes = order[pos : pos + args.batch]
                jobs = [(sampler.order[j], int(rng.integers(2**32))) for j in indexes]
                turns = 0 if crowds else int(rng.choice((0, 0, 0, 0, 1, 3)))
                if turns and sampler.sideways:
                    # A pasted 90-degree person must not get another quarter turn in this batch.
                    jobs = [
                        ((seed % len(sampler.rows), "full"), seed) if item[1] == "sideways" else (item, seed)
                        for item, seed in jobs
                    ]
                views = list(loader.map(sampler.render, jobs))
                t = (epoch - 1) + pos / len(order)
                lr = (
                    args.lr
                    * min(1.0, 0.1 + t / 0.6)
                    * (0.15 + 0.85 * (1 + math.cos(math.pi * t / args.epochs)) / 2)
                )
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                micro_batch = args.micro_batch or args.batch
                for offset in range(0, len(views), micro_batch):
                    tensor, batch = pack(views[offset : offset + micro_batch], turns, device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                        pred = model(tensor)
                    for branch in pred.values():
                        branch["scores"] = branch["scores"].float()
                        branch["boxes"] = branch["boxes"].float()
                    loss, _ = criterion(pred, batch)
                    loss = loss / len(views)
                    loss.sum().backward()
                    losses += loss.detach()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                ema.update(model)
                steps += 1
                if steps % 100 == 0:
                    print(f"epoch {epoch} batch {steps}, loss {(losses / steps).tolist()}", flush=True)
            criterion.update()
            detector = EagerDetector(ema.ema, "one2one", device)
            metrics = evaluate(detector, data, "val", args.val_stride, lateral=args.sideways)
            del detector
            quality = selection_score(metrics)
            if crowds:
                # The specialist can only supply extra boxes, so penalise false alarms.
                full = metrics["full"]
                quality = (2 * full["found"] - full["predicted"] - full["duplicates"]) / full["truth"]
            summary = dict(
                epoch=epoch,
                loss=(losses / steps).tolist(),
                validation=metrics,
                score=quality,
                elapsed_seconds=round(time.perf_counter() - start, 1),
            )
            report["history"].append(summary)
            if device.type == "cuda":
                report["gpu"] = dict(
                    name=torch.cuda.get_device_name(device),
                    peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20),
                    peak_reserved_mib=round(torch.cuda.max_memory_reserved(device) / 2**20),
                )
            if quality > best:
                best = quality
                report["selected_epoch"] = epoch
                save_model(args.output / "best.pt", ema.ema, epoch, metrics)
            save_model(args.output / "last.pt", ema.ema, epoch, metrics)
            write_json(args.output / "training.json", report)
            print(json.dumps(summary), flush=True)
    checks = export_detector(args.output / "best.pt", args.output / f"person-yolo26{args.size}.onnx")
    write_json(args.output / "export.json", checks)
    print("Selected", report["selected_epoch"], checks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--size", choices=OFFICIAL_HASHES, default="n", help="YOLO26 architecture size")
    p.add_argument("--selection", type=Path)
    p.add_argument("--closeup-repeats", type=int, default=0, help="Extra near-camera views per eligible scene")
    p.add_argument(
        "--context-manifest",
        type=Path,
        help="Replay fully reviewed camera views, small people and overlaps with scale jitter",
    )
    augmentation = p.add_mutually_exclusive_group()
    augmentation.add_argument(
        "--crowds",
        action="store_true",
        help="Fine-tune an auxiliary detector on crowded and small-person views",
    )
    augmentation.add_argument(
        "--sideways",
        action="store_true",
        help="Add quarter-turned foreground people on upright stages and evaluate held-out lateral views",
    )
    p.add_argument(
        "--positive-weight",
        type=float,
        default=1.0,
        help="BCE positive-class weight on the deployed one-to-one branch",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--initial", type=Path, help="Optional local copy of official YOLO26n or an unfused person checkpoint"
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=121127)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument(
        "--micro-batch",
        type=int,
        default=0,
        help="Images per forward pass; accumulate gradients for --batch images",
    )
    p.add_argument("--lr", type=float, default=0.00055)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--train-limit", type=int, default=0, help="Seeded frame subset for a smoke test")
    p.add_argument("--val-stride", type=int, default=1, help="Evaluate every Nth natural validation frame")
    train(parse_selection(p))
