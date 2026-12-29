"""Fine-tune a joint member/outfit model on person crops and corresponding clothing details."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from ..paths import parse_selection
from .data import digest, read_splits, training_inputs
from .model import GRID, SIDE, OutfitClassifier


def local_consistency(net, images, parent, regions):
    # Choose a patch centred on a visible annotation cell. Compare only cells in
    # the clothing ROI shared by the two views; the crop never receives an outfit label.
    valid = (regions > 127).flatten(1)
    ids = torch.nonzero(valid.any(1)).flatten()[: max(1, len(images) // 3)]
    if not len(ids):
        return parent.new_zeros(())
    cells = torch.multinomial(valid[ids].float(), 1).squeeze(1)
    extent = 6
    top = (cells // GRID - extent // 2).clamp(0, GRID - extent)
    left = (cells % GRID - extent // 2).clamp(0, GRID - extent)
    unit = SIDE // GRID
    pixels = torch.arange(unit * extent, device=images.device)
    local = images[
        ids[:, None, None],
        top[:, None, None] * unit + pixels[None, :, None],
        left[:, None, None] * unit + pixels[None, None, :],
    ]
    zoom = F.interpolate(local.permute(0, 3, 1, 2).float(), (SIDE, SIDE), mode="bilinear", align_corners=False)
    _, child = net.encode(zoom.round().to(torch.uint8).permute(0, 2, 3, 1))
    child = child.reshape(len(ids), GRID, GRID, -1).permute(0, 3, 1, 2)
    child = F.avg_pool2d(child, GRID // extent).permute(0, 2, 3, 1)
    coords = torch.arange(extent, device=images.device)
    yi, xi = top[:, None, None] + coords[None, :, None], left[:, None, None] + coords[None, None, :]
    target = parent.detach().reshape(len(images), GRID, GRID, -1)[ids[:, None, None], yi, xi]
    mask = (regions[ids[:, None, None], yi, xi] > 127).float()
    distance = 1 - F.cosine_similarity(child.float(), target.float(), dim=-1)
    return (distance * mask).sum() / mask.sum().clamp_min(1)


def augment_scene(image, masks, regions, silhouettes, backgrounds):
    n = len(image)
    image = image.permute(0, 3, 1, 2).float()
    alpha = silhouettes[:, None].float() / 255

    def uniform(*shape):
        return torch.rand(*shape, device=image.device)

    swap = uniform(n, 1, 1, 1) < 0.22
    background = F.interpolate(
        backgrounds.permute(0, 3, 1, 2).float(), (SIDE, SIDE), mode="bilinear", align_corners=False
    )
    image = torch.where(swap, image * alpha + background * (1 - alpha), image)
    # Small changes of the detector box retain the person and transform the
    # source grids with exactly the same mapping as the pixels.
    active = uniform(n) < 0.55
    theta = image.new_zeros(n, 2, 3)
    theta[:, 0, 0] = 1 + (uniform(n) * 0.2 - 0.08) * active
    theta[:, 1, 1] = 1 + (uniform(n) * 0.2 - 0.08) * active
    theta[:, :, 2] = (uniform(n, 2) * 0.09 - 0.045) * active[:, None]
    grid = F.affine_grid(theta, image.shape, align_corners=False)
    image = F.grid_sample(image, grid, padding_mode="border", align_corners=False)
    smaller = torch.stack((masks, regions), dim=1).float()
    grid = F.affine_grid(theta, smaller.shape, align_corners=False)
    smaller = F.grid_sample(smaller, grid, padding_mode="border", align_corners=False)
    gain = 0.87 + 0.26 * uniform(n, 1, 1, 1)
    image = torch.where(uniform(n, 1, 1, 1) < 0.35, image * gain, image)
    return image.permute(0, 2, 3, 1).clamp(0, 255).round().byte(), smaller[:, 0], smaller[:, 1]


def make_batch(arrays, indices, epoch, device):
    pixels, labels, compressed, masks, regions = arrays[:5]
    use_lowres = torch.rand(len(indices)) < 0.27
    image = pixels[indices].clone()
    image[use_lowres] = compressed[indices[use_lowres]]
    image = image.to(device)
    mask, region = masks[indices].to(device), regions[indices].to(device)
    if len(arrays) > 5:
        silhouettes, background = arrays[5:]
        tiles = background[torch.randint(len(background), (len(indices),))]
        image, mask, region = augment_scene(
            image, mask, region, silhouettes[indices].to(device), tiles.to(device)
        )
    rotation_group = (indices.to(device) + epoch) % 7
    for residue, turns in ((0, 1), (1, 3)):
        take = rotation_group == residue
        for field in (image, mask, region):
            field[take] = torch.rot90(field[take], turns, (1, 2))
    return image, labels[indices].to(device), mask, region


def fit(args):
    if args.epochs < 3 or args.batch < 2:
        raise ValueError("Use at least three epochs and a batch size of at least two")
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    train, val = read_splits(args.dataset, args.selection)
    pairs = sorted({(p["member"], p["outfit_id"]) for row in train for p in row["people"]})
    classes = {pair: i for i, pair in enumerate(pairs)}
    args.output.mkdir(parents=True, exist_ok=True)
    print(
        f"Loading {len(train)} training and {len(val)} validation frames, {len(pairs)} member/outfit pairs",
        flush=True,
    )
    arrays = tuple(
        map(
            torch.from_numpy,
            training_inputs(
                args.dataset, train, classes, args.seed, training=True, scene_augment=args.scene_augment
            ),
        )
    )
    vx, vy = training_inputs(args.dataset, val, classes, args.seed, training=False)
    val_pixels = torch.from_numpy(vx)
    labels = arrays[1]
    counts = torch.bincount(labels)
    sampler = counts.float().rsqrt()[labels]
    report = dict(
        seed=args.seed,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        scene_augment=args.scene_augment,
        train_people=len(labels),
        validation_people=len(vy),
        pairs=len(pairs),
        versions={k: version(k) for k in ("torch", "transformers", "numpy", "opencv-python", "pillow")},
        selection_sha256=digest(args.selection),
        annotations_sha256=digest(args.dataset / "annotations.jsonl"),
        partition_sha256=digest(args.dataset / "training-partition.json"),
        backbone_sha256=digest(args.backbone / "model.safetensors"),
        config_sha256=digest(args.backbone / "config.json"),
        history=[],
    )
    net = OutfitClassifier(args.backbone, pairs).to(device)
    warm = getattr(args, "initial", None)
    if warm:
        checkpoint = torch.load(warm, weights_only=True, map_location="cpu")
        if ([tuple(p) for p in checkpoint["pairs"]] != pairs
                or checkpoint["backbone_sha256"] != report["backbone_sha256"]
                or checkpoint["config_sha256"] != report["config_sha256"]):
            raise ValueError("Initial classifier requires identical outfit IDs and backbone")
        params = net.state_dict()
        params.update(checkpoint["state"])
        net.load_state_dict(params)
        report["initial_sha256"] = digest(warm)
        del checkpoint, params
    net.encoder.requires_grad_(False)
    upper = list(net.encoder.layer[-4:].parameters()) + list(net.encoder.norm.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": [*net.head.parameters(), *net.foreground.parameters()], "lr": 0.00008 if warm else 0.0008},
            {"params": upper, "lr": 0.000004 if warm else 0.000035},
        ],
        weight_decay=0.025,
    )
    best = -1.0
    print(f"Training {len(labels)} annotated people on {device}", flush=True)
    for epoch in range(1, args.epochs + 1):
        if epoch == (1 if warm else 3):
            for param in upper:
                param.requires_grad_(True)
        if epoch in (8, 11):
            for group in opt.param_groups:
                group["lr"] *= 0.45
        net.train()
        # Fixed RoPE, including during the supervised fine-tune.
        order = torch.cat(
            [torch.arange(len(labels)), torch.multinomial(sampler, len(labels) // 4, replacement=True)]
        )
        order = order[torch.randperm(len(order))]
        for indices in order.split(args.batch):
            image, label, mask, region = make_batch(arrays, indices, epoch, device)
            with torch.autocast(device.type, enabled=amp, dtype=torch.bfloat16):
                cls, patches = net.encode(image)
                scores, foreground = net.classify(cls, patches)
                loss = F.cross_entropy(scores.float(), label)
                loss += 0.15 * F.binary_cross_entropy_with_logits(
                    foreground.float(), mask.flatten(1).float() / 255
                )
                if epoch >= 3:
                    loss += 0.25 * local_consistency(net, image, patches, region)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        net.eval()
        with torch.inference_mode(), torch.autocast(device.type, enabled=amp, dtype=torch.bfloat16):
            predicted = torch.cat(
                [net(x.to(device)).argmax(1).cpu() for x in val_pixels.split(args.batch)]
            ).numpy()
        correct = predicted == vy
        macro = np.mean([correct[vy == label].mean() for label in np.unique(vy)])
        quality = 0.8 * correct.mean() + 0.2 * macro
        entry = dict(epoch=epoch, correct=int(correct.sum()), total=len(vy), macro=float(macro))
        report["history"].append(entry)
        if quality > best:
            best = quality
            report["best_epoch"] = epoch
            state = {name: p.detach().cpu() for name, p in net.named_parameters() if p.requires_grad}
            saved = args.output / "best.pt"
            torch.save(
                dict(
                    pairs=pairs,
                    state=state,
                    backbone_sha256=report["backbone_sha256"],
                    config_sha256=report["config_sha256"],
                    epoch=epoch,
                ),
                saved.with_suffix(".tmp"),
            )
            saved.with_suffix(".tmp").replace(saved)
        (args.output / "training.json").write_text(json.dumps(report, indent=2), "utf8")
        print(entry, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--initial", type=Path, help="Same-backbone checkpoint with identical classes")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1211)
    parser.add_argument("--batch", type=int, default=28)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--scene-augment",
        action="store_true",
        help="Vary framing, lighting and background while preserving the visible person",
    )
    fit(parse_selection(parser))
