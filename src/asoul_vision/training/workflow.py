"""Serializable, resumable training stages. Each worker releases its model memory on exit."""

import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from asoul_vision.assets import digest as fingerprint
from asoul_vision.assets import verify_models, write_json


@dataclass(frozen=True)
class Stage:
    name: str
    module: str
    argv: tuple
    outputs: tuple


def stages(args):
    """Assemble commands without creating files or importing runtime/training dependencies."""
    out = args.output
    data = ("--dataset", args.dataset, "--selection", args.dataset / "splits/selection.json")
    device = ("--device", args.device)
    b, large_dir, v = out / "B", out / "L", out / "V"
    graphs, pairs = out / "graphs", out / "pairs"
    primary, review, expert = (
        graphs / f"member-outfit-{tag}.onnx" for tag in ("dinov3", "review", "visibility")
    )
    n, s = (args.detectors / f"person-yolo26{size}.onnx" for size in ("n", "s"))
    continued = args.initial_n is not None
    detector_paths = {"n": n, "s": s}

    for name, work, backbone, batch in (
        ("base", b, args.base_backbone, args.base_batch),
        ("large", large_dir, args.large_backbone, args.large_batch),
    ):
        yield Stage(
            name,
            "outfit.train",
            (
                *data,
                *device,
                "--backbone",
                backbone,
                "--output",
                work,
                "--epochs",
                args.epochs,
                "--batch",
                batch,
                "--scene-augment",
                "--seed",
                1211,
                *(("--initial", args.initial_outfits / work.name / "best.pt")
                  if getattr(args, "initial_outfits", None) else ()),
            ),
            (work / "best.pt", work / "training.json"),
        )
    if continued:
        for size, initial in (("n", args.initial_n), ("s", args.initial_s)):
            target = out / "person" / size
            detector_paths[size] = target / f"person-yolo26{size}.onnx"
            yield Stage(
                "person-" + size,
                "person.train",
                (
                    *data,
                    *device,
                    "--size",
                    size,
                    "--initial",
                    initial,
                    "--context-manifest",
                    args.dataset / "splits/context.json",
                    "--closeup-repeats",
                    4 if size == "n" else 0,
                    "--epochs",
                    args.detector_epochs,
                    "--batch",
                    16,
                    "--micro-batch",
                    8,
                    "--lr",
                    0.0001,
                    "--threads",
                    6 if size == "n" else 4,
                    "--seed",
                    121127,
                    "--output",
                    target,
                ),
                (detector_paths[size], target / "best.pt"),
            )
    detector, confirm = detector_paths["n"], detector_paths["s"]
    for tag, folder, backbone, dest in (
        ("base", b, args.base_backbone, primary),
        ("large", large_dir, args.large_backbone, large_dir / "calibrated.onnx"),
        ("visibility", v, args.base_backbone, expert),
    ):
        checkpoint = (folder if folder == v else folder / "readout") / "best.pt"
        if folder == v:
            yield Stage(
                tag,
                "outfit.visibility",
                (
                    *data,
                    *device,
                    "--backbone",
                    backbone,
                    "--initial",
                    b / "readout/best.pt",
                    "--epochs",
                    args.visibility_epochs,
                    "--batch",
                    args.visibility_batch,
                    "--output",
                    folder,
                ),
                (checkpoint,),
            )
        else:
            yield Stage(
                tag + "-readout",
                "outfit.detected",
                (
                    *data,
                    *device,
                    "--backbone",
                    backbone,
                    "--checkpoint",
                    folder / "best.pt",
                    "--detector",
                    detector,
                    "--seed",
                    1127,
                    "--output",
                    checkpoint.parent,
                ),
                (checkpoint,),
            )
        raw = folder / "raw.onnx"
        yield Stage(
            tag + "-export",
            "outfit.export",
            (
                "--backbone",
                backbone,
                "--checkpoint",
                checkpoint,
                "--output",
                raw,
                *(("--visibility",) if folder == v else ()),
            ),
            (raw,),
        )
        yield Stage(
            tag + "-calibrate",
            "outfit.calibrate",
            (
                "--dataset",
                args.dataset,
                "--detector",
                detector,
                "--input",
                raw,
                "--output",
                dest,
                "--error-rate",
                args.base_error if folder == b else args.review_error,
                "--background-rate",
                args.background_rate,
                *(("--defer-below", args.defer_below) if folder == large_dir else ()),
            ),
            (dest, dest.with_suffix(".calibration.json")),
        )
    large, readout = large_dir / "calibrated.onnx", large_dir / "readout/best.pt"
    yield Stage(
        "proposals",
        "outfit.pair_proposals",
        (
            *data,
            "--detector",
            detector,
            "--confirm",
            confirm,
            "--base",
            primary,
            "--large",
            large,
            "--checkpoint",
            readout,
            "--output",
            pairs,
        ),
        (pairs / "proposals.json", pairs / "val-boxes.npz"),
    )
    yield Stage(
        "features",
        "outfit.pair_features",
        (
            *data,
            *device,
            "--backbone",
            args.large_backbone,
            "--checkpoint",
            readout,
            "--batch",
            args.feature_batch,
            "--output",
            pairs,
        ),
        (pairs / "features.json",),
    )
    yield Stage(
        "comparison",
        "outfit.pair_train",
        (*device, "--cache", pairs, "--output", pairs, "--epochs", args.pair_epochs, "--seed", 1212),
        (pairs / "report.json",),
    )
    yield Stage(
        "review-export",
        "outfit.pair_export",
        (
            "--run",
            pairs,
            "--backbone",
            args.large_backbone,
            "--checkpoint",
            readout,
            "--large",
            large,
            "--output",
            review,
        ),
        (review,),
    )
    destinations = [("policy", out / "models", n, s)]
    if continued:
        destinations.append(("continued-policy", out / "continued/models", detector, confirm))
    for name, dest, primary_detector, secondary_detector in destinations:
        yield Stage(
            name,
            "outfit.fit_review",
            (
                *data,
                "--models",
                graphs,
                "--detector",
                primary_detector,
                "--confirm",
                secondary_detector,
                "--output",
                dest,
                "--error-rate",
                args.review_error,
                "--background-rate",
                args.background_rate,
                "--external",
                *args.external,
            ),
            (dest / "manifest.json", dest / "review-policy.json"),
        )


def training_summary(rows):
    people = Counter(
        "outfit_cards" if r.get("annotation_scope") == "outfit_cards" else r["kind"]
        for r in rows
        for _ in r["people"]
    )
    return dict(
        rows=len(rows),
        people=sum(people.values()),
        by_kind=dict(people),
        outfits=len({(p["member"], p["outfit_id"]) for r in rows for p in r["people"]}),
    )


def held_out_digest(rows, excluded):
    """Special evaluation frames can be stored in train but excluded from fitting."""
    ids = sorted((row["split"], row["id"]) for row in rows if row["split"] in ("val", "test"))
    reserved = {"splits": ids, "exclude_from_fit": sorted(excluded)}
    return hashlib.sha256(json.dumps(reserved).encode()).hexdigest()


def check_initial_outfits(source, expected):
    previous = json.loads((source / "run.json").read_text("utf8"))
    proof = json.loads((source / "held-out.json").read_text("utf8"))
    if proof.get("digest") != expected or proof.get("inputs") != previous["config"]["inputs"]:
        raise ValueError("Warm start requires the same validation, test and excluded images. Train from scratch.")
    for stage, folder in (("base", "B"), ("large", "L")):
        outputs = previous["completed"].get(stage, {})
        if fingerprint(source / folder / "best.pt") not in outputs.values():
            raise ValueError(f"Unverified warm-start checkpoint for {stage}")


def sample_digest(dataset, rows):
    """An edited mask can change training even if the JSONL and IDs did not change."""
    files = set()
    for row in rows:
        files.add(row["image"])
        for person in row["people"]:
            files.update(person[key] for key in ("mask", "clothing_mask") if person.get(key))
    value = hashlib.sha256()
    for name in sorted(files):
        value.update(name.encode("utf8") + b"\0")
        value.update(bytes.fromhex(fingerprint(dataset / name)))
    return value.hexdigest()


def manifest(args, plan):
    dataset = args.dataset
    paths = [
        dataset / "annotations.jsonl",
        dataset / "training-partition.json",
        dataset / "splits/selection.json",
        *args.external,
    ]
    for backbone in (args.base_backbone, args.large_backbone):
        paths.extend(backbone / n for n in ("config.json", "model.safetensors"))
    if getattr(args, "initial_outfits", None):
        paths.extend(args.initial_outfits / size / "best.pt" for size in ("B", "L"))
    paths.extend(args.detectors / f"person-yolo26{size}.onnx" for size in ("n", "s"))
    if args.initial_n:
        paths.extend((args.initial_n, args.initial_s, dataset / "splits/context.json"))
    for path in args.external:
        paths.extend(
            Path(item["image"]) for item in json.loads(path.read_text("utf8")) if item.get("split") == "train"
        )
    return dict(
        inputs={str(path.resolve()): fingerprint(path) for path in paths},
        commands={step.name: [step.module, *map(str, step.argv)] for step in plan},
    )


def run(args):
    if bool(args.initial_n) != bool(args.initial_s):
        raise ValueError("Supply both --initial-n and --initial-s, or neither")
    if (
        min(
            args.epochs,
            args.detector_epochs,
            args.visibility_epochs,
            args.pair_epochs,
            args.base_batch,
            args.large_batch,
            args.visibility_batch,
            args.feature_batch,
        )
        < 1
    ):
        raise ValueError("Epoch counts and batch sizes must be positive")
    if args.epochs < 3 or min(args.base_batch, args.large_batch) < 2:
        raise ValueError("The backbone runs need at least three epochs and batches of two")
    if not math.isfinite(args.defer_below):
        raise ValueError("Expected a finite deferral threshold")
    if not all(0 <= x < 1 for x in (args.base_error, args.review_error, args.background_rate)):
        raise ValueError("Error budgets must be in [0, 1)")
    plan = list(stages(args))
    if args.through and args.through not in {s.name for s in plan}:
        raise ValueError("Unknown stage. Use --dry-run to list the stages.")
    if args.dry_run:
        for step in plan:
            print(
                step.name,
                subprocess.list2cmdline(
                    [sys.executable, "-m", "asoul_vision.training." + step.module, *map(str, step.argv)]
                ),
            )
            if step.name == args.through:
                break
        return
    from .outfit.data import read_splits
    from .person.samples import Examples

    data = Examples(args.dataset)
    train, val = read_splits(args.dataset, args.dataset / "splits/selection.json")
    if not train or not val or not data.full_frames("val"):
        raise ValueError("The reviewed training and full-frame validation sets must be non-empty")
    if args.output.resolve() in (args.detectors.resolve(), args.detectors.resolve().parent):
        raise ValueError("Choose an independent output directory for the training run")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a fresh output directory, or --resume for an identical run")
    config = manifest(args, plan)
    held_out = held_out_digest(data.rows.values(), data.excluded)
    if args.initial_outfits:
        check_initial_outfits(args.initial_outfits, held_out)
    config["sample_digest"] = sample_digest(args.dataset, [*train, *val])
    config["training"] = training_summary(train)
    print("Reviewed training sample counts", config["training"], flush=True)
    log = args.output / "run.json"
    if args.resume:
        previous = json.loads(log.read_text("utf8"))
        if previous["config"] != config:
            raise ValueError("Training inputs or commands changed. Start a new run.")
        done = previous["completed"]
    else:
        args.output.mkdir(exist_ok=True, parents=True)
        done = {}

    write_json(args.output / "held-out.json", dict(digest=held_out, inputs=config["inputs"]))

    def record():
        write_json(log, dict(config=config, completed=done))

    record()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["YOLO_AUTOINSTALL"] = "false"
    if args.device == "cpu":
        env["ZV_CPU"] = "1"
        env.pop("ZV_REQUIRE_CUDA", None)
    for step in plan:
        if step.name in done:
            if done[step.name] != {str(p): fingerprint(p) for p in step.outputs}:
                raise ValueError(f"Changed output from {step.name}")
        else:
            print(f"Training stage {step.name}", flush=True)
            subprocess.run(
                [sys.executable, "-u", "-m", "asoul_vision.training." + step.module, *map(str, step.argv)],
                check=True,
                env=env,
            )
            done[step.name] = {str(p): fingerprint(p) for p in step.outputs}
            record()
        if step.module == "outfit.fit_review":
            verify_models(step.outputs[0].parent)
        if step.name == args.through:
            break
