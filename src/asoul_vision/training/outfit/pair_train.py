"""Fit a local pair comparator with and without supervised contrastive learning.

Training uses only training features, with the winner selected on validation.
Optional diagnostic splits are scored after the validation choice is frozen.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from asoul_vision.pair_rescue import catalog_confidence

from .data import digest

TOP = 5


def contrast(embeddings, labels, temperature=0.10):
    """Supervised contrastive loss. Singletons are negatives only, never their own positives."""
    logits = embeddings @ embeddings.T / temperature
    diagonal = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    same = (labels[:, None] == labels[None, :]) & ~diagonal
    logp = logits.masked_fill(diagonal, -1e4).log_softmax(1)
    count = same.sum(1)
    per_image = -(logp * same).sum(1) / count.clamp_min(1)
    return per_image.sum() / (count > 0).sum().clamp_min(1)


class Compare(nn.Module):
    """Two competing classes attend to the same cells and can both lose to 'neither'."""

    def __init__(self, classes, channels=1024, width=128):
        super().__init__()
        self.register_buffer("center", torch.zeros(channels))
        self.project = nn.Sequential(
            nn.LayerNorm(channels), nn.Linear(channels, width), nn.LayerNorm(width), nn.GELU()
        )
        self.keys = nn.Parameter(torch.randn(classes, width) * 0.03)
        self.vote = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, patches, foreground, candidates):
        z = self.project(patches.float() - self.center)
        gate = foreground.sigmoid().clamp_min(1e-5)
        if self.training:
            # Paired comparisons use the same surviving regions on both sides.
            gate = gate.masked_fill(torch.rand_like(gate) < 0.20, 1e-5)
        query = F.normalize(self.keys, dim=-1)
        pooled = F.normalize((z * gate[:, :, None]).sum(1).float(), dim=-1)
        auxiliary = (pooled @ query.T).float() * 24
        support = (F.normalize(z, dim=-1) @ query[candidates].transpose(1, 2)).float()
        a, b = support.unsqueeze(3), support.unsqueeze(2)
        attention = (8 * torch.maximum(a, b) + gate.log()[:, :, None, None]).softmax(1)
        local = (attention * a).sum(1)
        other = local.transpose(1, 2)
        global_score = auxiliary.gather(1, candidates).unsqueeze(2).expand_as(local)
        data = torch.stack([local * 16, (local - other) * 16, global_score], dim=-1)
        vote = self.vote(data).squeeze(-1).float()
        logits = torch.stack([vote, vote.transpose(1, 2), torch.zeros_like(vote)], dim=-1)
        prob = logits.softmax(-1)
        delta = (prob[..., 0] - prob[..., 1]).sum(2) / (TOP - 1)
        return delta, logits, auxiliary, pooled


def pair_loss(logits, candidates, labels):
    hit = candidates == labels[:, None]
    target = torch.where(hit.unsqueeze(2), 0, torch.where(hit.unsqueeze(1), 1, 2))
    diagonal = torch.eye(candidates.shape[1], dtype=torch.bool, device=labels.device)
    return F.cross_entropy(logits.flatten(0, 2), target.masked_fill(diagonal, -100).flatten())


def load(cache, split, device, expected=None):
    with np.load(cache / f"{split}-meta.npz") as data:
        d = dict(data)
    if "split" in d and str(d["split"]) != split:
        raise ValueError(f"Feature split does not match {split}")
    if expected is not None:
        for key in ("checkpoint", "selection", "pairs"):
            if not np.array_equal(d[key], expected[key]):
                raise ValueError(f"Inconsistent {key} in {split} features")
    d["x"] = torch.from_numpy(np.load(cache / f"{split}-patch.npy")).to(device)
    count = len(d["y"]) if split == "train" else int(d["review"].sum())
    if len(d["x"]) != count or d["x"].shape[:2] != d["fg"].shape:
        raise ValueError(f"Inconsistent patch or mask counts in {split} features")
    d["mask"] = torch.tensor(d["fg"], device=device)
    if split != "train":
        d["ids"] = torch.tensor(np.argsort(-d["l"][d["review"]], axis=1)[:, :TOP].copy(), device=device)
    return d


def mine(train, device):
    """Mine visually close different outfits of the same member using training features only."""
    mask = train["mask"].sigmoid()
    centers = torch.cat(
        [
            (x.float() * m[:, :, None]).sum(1) / m.sum(1).clamp_min(0.001)[:, None]
            for x, m in zip(train["x"].split(32), mask.split(32))
        ]
    )
    y = torch.tensor(train["y"], device=device)
    original = torch.tensor(train["first"], device=device)
    center = centers[original].mean(0)
    desc = F.normalize(centers - center, dim=1)
    members = torch.tensor(np.unique(train["pairs"][:, 0], return_inverse=True)[1], device=device)
    support = desc.new_zeros(len(members), desc.shape[1])
    support.index_add_(0, y[original], desc[original])
    sim = desc @ F.normalize(support, dim=1).T
    ids = torch.arange(len(members), device=device)
    same = (members[y, None] == members[None, :]) & (y[:, None] != ids)
    if int(same.sum(1).min()) < TOP - 1:
        raise ValueError("Need at least five outfits per member for hard-negative mining")
    hard = sim.masked_fill(~same, -1e4).topk(TOP - 1).indices
    return center, y, torch.cat([y[:, None], hard], dim=1)


@torch.inference_mode()
def corrections(net, data):
    net.eval()
    if len(data["ids"]) == 0:
        return np.zeros((0, len(data["pairs"])), dtype=np.float32)
    delta = torch.cat(
        [
            net(x, mask, ids)[0]
            for x, mask, ids in zip(data["x"].split(32), data["mask"].split(32), data["ids"].split(32))
        ]
    )
    out = torch.zeros((len(delta), len(data["pairs"])), device=delta.device)
    return out.scatter(1, data["ids"], delta).cpu().numpy()


def stats(d, cal, correction=None, factor=0.0):
    y, bg, review = d["y"], d["bg"], d["review"]
    scores = d["l"][review].copy()
    if correction is not None:
        scores += factor * correction
    labels = d["b"].argmax(1)
    labels[review] = scores.argmax(1)
    shown = catalog_confidence(d["b"], cal["base_gap"]) >= cal["base_threshold"]
    shown[review] = catalog_confidence(scores, cal["gap_weight"]) >= cal["threshold"]
    correct = (labels == y) & shown
    wrong = (labels != y) & shown & ~bg
    previous = (d["l"][review].argmax(1) == y[review]) & (
        catalog_confidence(d["l"][review], cal["gap_weight"]) >= cal["threshold"]
    )
    f1 = 2 * correct.sum() / max(int(d["total"] + correct.sum() + wrong.sum()), 1)
    return dict(
        people=int(d["total"]),
        correct=int(correct.sum()),
        wrong=int(wrong.sum()),
        matched_wrong=int((wrong & (y >= 0)).sum()),
        background=int((bg & shown).sum()),
        top_correct=int((labels == y).sum()),
        gained=int((correct[review] & ~previous).sum()),
        lost=int((previous & ~correct[review]).sum()),
        f1=float(f1),
    )


def fit(args, train, val, mining, coefficient):
    torch.manual_seed(args.seed)
    center, y, candidates = mining
    net = Compare(len(train["pairs"])).to(args.device)
    net.center.copy_(center)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=1e-4)
    baseline = stats(val, args.cal)
    best, history = None, []
    branch = "contrast" if coefficient else "pair"
    weights = y.bincount()[y].float().rsqrt()
    for epoch in range(1, args.epochs + 1):
        net.train()
        order = torch.cat(
            [
                torch.randperm(len(y), device=args.device),
                torch.multinomial(weights, len(y) // 3, replacement=True),
            ]
        )
        for ids in order[torch.randperm(len(order), device=args.device)].split(64):
            with torch.autocast(
                args.device,
                dtype=torch.bfloat16,
                enabled=args.device == "cuda" and torch.cuda.is_bf16_supported(),
            ):
                _, logits, aux, pooled = net(train["x"][ids], train["mask"][ids], candidates[ids])
            loss = pair_loss(logits, candidates[ids], y[ids]) + 0.4 * F.cross_entropy(aux, y[ids])
            if coefficient:
                loss += coefficient * contrast(pooled, y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        schedule.step()
        delta = corrections(net, val)
        trials = []
        for factor in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
            result = stats(val, args.cal, delta, factor)
            trials.append(dict(epoch=epoch, factor=factor, **result))
            if result["wrong"] > baseline["wrong"] or result["background"] > baseline["background"]:
                continue
            quality = result["f1"], -result["lost"], -factor
            if best is None or quality > best[0]:
                best = quality, trials[-1]
                torch.save(
                    dict(
                        state=net.state_dict(),
                        factor=factor,
                        epoch=epoch,
                        pairs=train["pairs"].tolist(),
                        checkpoint=str(train["checkpoint"]),
                        selection=str(train["selection"]),
                    ),
                    args.output / f"{branch}.pt",
                )
        history.extend(trials)
        print(branch, epoch, best[1] if best else "over budget", flush=True)
    return dict(coefficient=coefficient, selected=best[1] if best else None, history=history)


def choose_branch(feasible, baseline):
    """Only strictly improving validation results can replace the baseline."""
    winner = max(feasible, key=lambda k: feasible[k]["f1"], default=None)
    return winner if winner and feasible[winner]["f1"] > baseline["f1"] else None


def run(args):
    torch.set_num_threads(3)
    args.output.mkdir(parents=True, exist_ok=True)
    index = json.loads((args.cache / "features.json").read_text("utf8"))
    recipe = index["recipe"]
    args.cal = recipe["calibration"]

    def checked(split, expected=None):
        for suffix in ("meta.npz", "patch.npy"):
            name = f"{split}-{suffix}"
            if index["files"].get(name) != digest(args.cache / name):
                raise ValueError(f"Stale feature file {name}")
        data = load(args.cache, split, args.device, expected)
        if (
            str(data["selection"]) != recipe["selection"]
            or str(data["checkpoint"]) != recipe["inputs"]["checkpoint"]
        ):
            raise ValueError("Inconsistent comparison feature manifest")
        return data

    train = checked("train")
    val = checked("val", train)
    mining = mine(train, args.device)
    report = dict(
        train_people=int(train["first"].sum()),
        train_views=len(train["y"]),
        selection=str(train["selection"]),
        checkpoint=str(train["checkpoint"]),
        seed=args.seed,
        calibration=args.cal,
        inputs=recipe["inputs"],
        baseline={"val": stats(val, args.cal)},
        branches={},
    )
    path = args.output / "report.json"
    for name, coefficient in (("pair", 0.0), ("contrast", 0.2)):
        report["branches"][name] = fit(args, train, val, mining, coefficient)
        path.write_text(json.dumps(report, indent=2), "utf8")
    feasible = {key: r["selected"] for key, r in report["branches"].items() if r["selected"]}
    report["winner"] = choose_branch(feasible, report["baseline"]["val"])
    path.write_text(json.dumps(report, indent=2), "utf8")
    print("Validation", report["baseline"]["val"], "winner", report["winner"], flush=True)
    del mining, val
    for split in ("test", "external"):
        if split not in index["splits"]:
            continue
        data = checked(split, train)
        report["baseline"][split] = stats(data, args.cal)
        for key in feasible:
            ck = torch.load(args.output / f"{key}.pt", weights_only=True, map_location="cpu")
            net = Compare(len(train["pairs"])).to(args.device)
            net.load_state_dict(ck["state"])
            report["branches"][key][split] = stats(data, args.cal, corrections(net, data), ck["factor"])
            print(key, split, report["branches"][key][split], flush=True)
        del data
    if args.device == "cuda":
        report["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    path.write_text(json.dumps(report, indent=2), "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=1212)
    parser.add_argument("--epochs", type=int, default=16)
    run(parser.parse_args())
