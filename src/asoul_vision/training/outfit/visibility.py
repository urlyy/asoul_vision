"""Train a visibility-aware outfit expert on original, partial, occluded and moving people.

Run with python -m asoul_vision.training.outfit.visibility --help. Only training persons and
in-memory crops are used for gradients. Validation selects a checkpoint on whole and
limited views. No new label is inferred from the recording or the frame filename.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from asoul_vision.data import rgb

from ..paths import parse_selection
from . import GRID, SIDE
from .data import digest, patch_mask, read_splits
from .model import OutfitClassifier


class VisibilityExpert(OutfitClassifier):
    """A shared backbone with foreground attention and view-conditioned residuals."""

    def __init__(self, backbone, pairs):
        super().__init__(backbone, pairs)
        width = self.encoder.config.hidden_size
        self.parts = nn.Linear(width, 6)
        self.patches = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU())
        self.neck = nn.Sequential(nn.Linear(6 * 128, 384), nn.LayerNorm(384), nn.GELU())
        self.view = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 5))
        self.identity = nn.Linear(384, len({p[0] for p in pairs}))
        self.residual = nn.Linear(384, 5 * len(pairs))
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def details(self, pixels):
        cls, patches = self.encode(pixels)
        whole, fg = self.pool(cls, patches)
        views = self.view(whole).float()
        attention = self.parts(patches).transpose(1, 2).float()
        attention = (attention + F.logsigmoid(fg.float())[:, None]).softmax(-1)
        local = self.patches(attention @ patches)
        summary = self.neck(F.dropout1d(local, p=0.12, training=self.training).flatten(1))
        experts = self.residual(summary).view(-1, 5, self.residual.out_features // 5)
        residual = (views.softmax(1).unsqueeze(2) * experts).sum(1)
        return self.head(whole).float() + residual, fg, attention, views, self.identity(summary)

    def forward(self, pixels):
        return self.details(pixels)[0]


def view_of(row, person, fraction):
    """Find an upper camera inside a tall person; retighten on the visible silhouette."""
    x, y, r, b = person["box"]
    if b - y < 1.5 * (r - x) or b - y < 100 or y < 0.005 * row["height"]:
        return None
    return max(1, round((b - y) * fraction))


def prepare(root, rows, classes, seed, train):
    rng = np.random.default_rng(seed)
    images, labels, masks, modes, upright = [], [], [], [], []
    for row in rows:
        image = rgb(root / row["image"])
        for p in row["people"]:
            x, y, r, b = p["box"]
            crop = image[y:b, x:r]
            label = classes[p["member"], p["outfit_id"]]
            mask = patch_mask(root, p["mask"], p["box"], (image.shape[1], image.shape[0]), SIDE)

            def add(view, alpha, mode, tall):
                images.append(cv2.resize(view, (SIDE, SIDE), interpolation=cv2.INTER_AREA))
                masks.append(cv2.resize(alpha, (SIDE, SIDE), interpolation=cv2.INTER_AREA))
                labels.append(label)
                modes.append(mode)
                upright.append(tall)

            tall = view_of(row, p, 0.5) is not None
            add(crop, mask, 0, tall)
            if not tall:
                continue
            fractions = (rng.uniform(0.21, 0.36), rng.uniform(0.42, 0.74)) if train else (0.22, 0.32, 0.54)
            for fraction in fractions:
                end = view_of(row, p, fraction)
                cut = mask[: max(1, round(SIDE * fraction))]
                _, xs = np.nonzero(cut > 127)
                if not len(xs):
                    continue
                left, right = xs.min(), xs.max() + 1
                a, c = round(left * (r - x) / SIDE), round(right * (r - x) / SIDE)
                if c - a >= 8:
                    add(crop[:end, a:c], cut[:, left:right], 1 if fraction < 0.38 else 2, False)
    # Keep camera identity separate from the class target.
    return tuple(torch.from_numpy(np.asarray(v)) for v in (images, labels, masks, modes, upright))


def augment(images, masks, mode, upright, previous):
    """Synchronize spatial changes with silhouettes; dynamic erase uses past part maps."""
    n = len(images)
    device = images.device
    a = masks[:, None].float() / 255
    x = images.permute(0, 3, 1, 2).float()
    r = torch.rand(n, device=device)
    partial = (mode == 0) & upright & (r < 0.19)
    factor = 0.34 + torch.rand(n, device=device) * 0.48
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = 0.88 + torch.rand(n, device=device) * 0.17
    theta[:, 1, 1] = torch.where(partial, factor, 0.9 + 0.14 * torch.rand_like(r))
    theta[:, 0, 2] = 0.12 * torch.rand_like(r) - 0.06
    theta[:, 1, 2] = torch.where(partial, factor - 1, 0.10 * torch.rand_like(r) - 0.05)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    mode = torch.where(partial, 2, mode)
    # Drop one salient region rather than relying on a single head or accessory.
    peak = previous.flatten(1).argmax(1)
    pos = (torch.arange(SIDE, device=device) + 0.5) / SIDE
    drop = (pos[None, :, None] - (peak // GRID + 0.5)[:, None, None] / GRID).abs() < 0.12
    drop = drop & ((pos[None, None, :] - (peak % GRID + 0.5)[:, None, None] / GRID).abs() < 0.14)
    use_drop = (r > 0.92) & (mode == 0) & (previous.amax((1, 2)) > 0)
    drop = drop[:, None] & use_drop[:, None, None, None]
    x = torch.where(drop, x.mean((2, 3), keepdim=True), x)
    a = torch.where(drop, 0.0, a)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    a = F.grid_sample(a, grid, padding_mode="border", align_corners=False)
    # A real neighbouring silhouette can enter from either side.
    occlude = (r >= 0.19) & (r < 0.36) & (mode == 0)
    offset = int(SIDE * 0.71)
    alpha = F.pad(a.roll(1, 0)[:, :, :, offset:], (0, offset))
    other = F.pad(x.roll(1, 0)[:, :, :, offset:], (0, offset))
    flip = torch.rand(n, 1, 1, 1, device=device) < 0.5
    alpha = torch.where(flip, alpha.flip(3), alpha) * occlude[:, None, None, None]
    other = torch.where(flip, other.flip(3), other)
    # An empty edge or a neighbour entirely on the background hides no detail.
    occlude = (alpha * a).sum((1, 2, 3)) >= 1.0
    x, a = x * (1 - alpha) + other * alpha, a * (1 - alpha)
    mode = torch.where(occlude | use_drop, 3, mode)
    # Simulate low resolution or motion streaks without changing relative colours.
    degrade = (r > 0.36) & (r < 0.58)
    small = F.interpolate(F.avg_pool2d(x, 3), size=SIDE, mode="bilinear", align_corners=False)
    blur = F.avg_pool2d(x, (1, 9), stride=1, padding=(0, 4), count_include_pad=False)
    x = torch.where(degrade[:, None, None, None], torch.where(flip, small, blur), x)
    turn = (r >= 0.58) & (r < 0.73) & (mode == 0)
    for turns, take in ((1, turn & (r < 0.655)), (3, turn & (r >= 0.655))):
        x[take] = torch.rot90(x[take], turns, (2, 3))
        a[take] = torch.rot90(a[take], turns, (2, 3))
    mode = torch.where(turn | (degrade & (mode == 0)), 4, mode)
    x = x * (0.88 + 0.24 * torch.rand(n, 1, 1, 1, device=device))
    return x.round().clamp(0, 255).byte().permute(0, 2, 3, 1), F.avg_pool2d(a, SIDE // GRID).flatten(1), mode


def fit(args):
    started = time.monotonic()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    train, val = read_splits(args.dataset, args.selection)
    ck = torch.load(args.initial, weights_only=True, map_location="cpu")
    if (
        digest(args.backbone / "model.safetensors") != ck["backbone_sha256"]
        or digest(args.backbone / "config.json") != ck["config_sha256"]
    ):
        raise ValueError("Initial weights do not match backbone")
    pairs = ck["pairs"]
    classes = {tuple(p): i for i, p in enumerate(pairs)}
    names = sorted({p[0] for p in pairs})
    owners = torch.tensor([names.index(p[0]) for p in pairs], device=device)
    net = VisibilityExpert(args.backbone, pairs)
    state = net.state_dict()
    state.update(ck["state"])
    net.load_state_dict(state)
    del state, ck
    net.to(device)
    net.encoder.requires_grad_(False)
    upper = list(net.encoder.layer[-3:].parameters()) + list(net.encoder.norm.parameters())
    heads = [
        p
        for m in [net.parts, net.patches, net.neck, net.view, net.identity, net.residual]
        for p in m.parameters()
    ]
    opt = torch.optim.AdamW(
        [
            dict(params=heads, lr=0.0007),
            dict(params=[*net.foreground.parameters(), *net.head.parameters()], lr=0.00004),
            dict(params=upper, lr=0.000009),
        ],
        weight_decay=0.025,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    print("Loading training people and rendering partial views", flush=True)
    images, labels, masks, modes, tall = prepare(args.dataset, train, classes, args.seed, True)
    vi, vy, _, vm, _ = prepare(args.dataset, val, classes, args.seed, False)
    weights = labels.bincount().float().rsqrt()[labels]
    memory = torch.zeros(len(labels), GRID, GRID, device=device)
    report = dict(
        annotations=digest(args.dataset / "annotations.jsonl"),
        partition=digest(args.dataset / "training-partition.json"),
        selection=digest(args.selection),
        initial=digest(args.initial),
        backbone=digest(args.backbone / "model.safetensors"),
        seed=args.seed,
        passes=args.epochs,
        batch=args.batch,
        views=dict(Counter(modes.tolist())),
        val_views=dict(Counter(vm.tolist())),
        history=[],
    )
    print(report, flush=True)
    best = -1
    for epoch in range(1, args.epochs + 1):
        if epoch == 2:
            for p in upper:
                p.requires_grad_(True)
        if epoch in (4, 6):
            for g in opt.param_groups:
                g["lr"] *= 0.45
        net.train()
        order = torch.cat(
            [torch.arange(len(labels)), torch.multinomial(weights, len(labels) // 4, replacement=True)]
        )
        for ids in order[torch.randperm(len(order))].split(args.batch):
            idx = ids.to(device)
            pixels, alpha, mode = augment(
                images[ids].to(device),
                masks[ids].to(device),
                modes[ids].to(device),
                tall[ids].to(device),
                memory[idx],
            )
            y = labels[ids].to(device)
            with torch.autocast(device.type, enabled=amp, dtype=torch.bfloat16):
                logits, fg, att, view, identity = net.details(pixels)
                # Partial views with only a head need not determine the outfit.
                trust = torch.where(mode == 1, 0.18, torch.where(mode == 3, 0.7, 1.0))
                loss = (F.cross_entropy(logits, y, reduction="none") * trust).mean()
                loss += 0.3 * F.cross_entropy(identity.float(), owners[y])
                loss += 0.12 * F.cross_entropy(view, mode)
                loss += 0.18 * F.binary_cross_entropy_with_logits(fg.float(), alpha)
                direction = F.normalize(att, dim=-1)
                diversity = direction @ direction.transpose(1, 2)
                loss += 0.06 * (diversity.float().square().sum((1, 2)) - 6).mean() / 30
                if epoch > 1:
                    off_member = owners[None] != owners[y, None]
                    negative = logits.masked_fill(off_member | F.one_hot(y, len(pairs)).bool(), -1e4).amax(1)
                    loss += (
                        0.1 * (F.relu(negative - logits.gather(1, y[:, None]).flatten() + 1.5) * trust).mean()
                    )
            memory[idx] = torch.where(
                (mode == 0)[:, None, None], att.detach().mean(1).reshape(-1, GRID, GRID), memory[idx]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        net.eval()
        with torch.inference_mode(), torch.autocast(device.type, enabled=amp, dtype=torch.bfloat16):
            v = torch.cat([net(batch.to(device)).cpu() for batch in vi.split(args.batch)])
        correct = v.argmax(1) == vy
        hits = [int(correct[vm == i].sum()) for i in range(3)]
        acc = [float(correct[vm == i].float().mean()) if (vm == i).any() else None for i in range(3)]
        macro = np.mean([float(correct[(vm == 0) & (vy == i)].float().mean()) for i in vy.unique()])
        # New small partitions may contain no eligible upright validation views.
        whole = 0.45 * acc[0] + 0.15 * macro
        partial = [value for value in acc[1:] if value is not None]
        score = (whole + 0.2 * sum(partial)) / (0.6 + 0.2 * len(partial))
        record = dict(
            epoch=epoch,
            correct=hits,
            acc=acc,
            macro=float(macro),
            quality=float(score),
            elapsed=round(time.monotonic() - started),
        )
        report["history"].append(record)
        if score > best:
            best = score
            report["best_epoch"] = epoch
            path = args.output / "best.pt"
            state = {
                k: v.detach().cpu()
                for k, v in net.named_parameters()
                if not k.startswith("encoder.")
                or k.startswith("encoder.norm.")
                or (k.startswith("encoder.layer.") and int(k.split(".")[2]) >= len(net.encoder.layer) - 4)
            }
            torch.save(
                dict(
                    pairs=pairs,
                    state=state,
                    epoch=epoch,
                    backbone_sha256=report["backbone"],
                    config_sha256=digest(args.backbone / "config.json"),
                ),
                path.with_suffix(".tmp"),
            )
            path.with_suffix(".tmp").replace(path)
        (args.output / "training.json").write_text(json.dumps(report, indent=2), "utf8")
        print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1212)
    fit(parse_selection(parser))
