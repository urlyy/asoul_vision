"""Run each model set in a fresh process so both detector and review paths share one root."""

import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

from asoul_vision.assets import MODEL_DIR, verify_models, write_json


def benchmark(pipe, dataset, count, warmup):
    import numpy as np

    from asoul_vision.data import rgb

    from .person.samples import Examples

    rows = Examples(dataset).full_frames("val")
    if count < 1 or warmup < 0 or not rows:
        raise ValueError("Supply positive frame count and non-negative warmup on nonempty validation data")
    selected = np.linspace(0, len(rows) - 1, min(count, len(rows)), dtype=int)
    for i in range(warmup):
        pipe.predict(rgb(dataset / rows[i % len(rows)]["image"]))
    elapsed, shown = [], 0
    for i in selected:
        image = rgb(dataset / rows[i]["image"])
        start = perf_counter()
        labels = pipe.predict(image)
        elapsed.append((perf_counter() - start) * 1000)
        shown += len(labels)
    return dict(
        frames=len(elapsed),
        warmup=warmup,
        accepted=shown,
        mean_ms=float(np.mean(elapsed)),
        median_ms=float(np.median(elapsed)),
        p95_ms=float(np.percentile(elapsed, 95)),
    )


def external(pipe, path):
    from asoul_vision.data import rgb

    images = json.loads(path.read_text("utf8"))
    if not images or not all(isinstance(p, str) for p in images):
        raise ValueError("Expected a nonempty JSON array of held-out negative image paths")
    result = Counter(images=len(images))
    for item in images:
        image = rgb(Path(item))
        shown = pipe.predict(image)
        one = pipe.classify(image, [(0, 0, image.shape[1], image.shape[0])])
        result.update(
            full_false_images=int(bool(shown)),
            full_false_boxes=len(shown),
            crop_false_images=int(bool(one[0].get("member"))),
        )
    return dict(result)


def evaluate(args, pipe):
    from .evaluate_catalog_pipeline import camera_views, score, score_cards
    from .evaluate_catalog_pipeline import evaluate as full
    from .person.samples import Examples

    results = {}
    if args.clips:
        from .evaluate_live import replay

        clips = json.loads(args.clips.read_text("utf8"))
        if not clips:
            raise ValueError("Empty clip manifest")
        total = Counter()
        for i, clip in enumerate(clips):
            values = replay(pipe, clip, stride=args.stride, lag=args.lag, temporal=not args.frame_only)
            results[f"clip_{i}"] = dict(values)
            total.update(values)
        results["live"] = dict(total)
    else:
        data = Examples(args.dataset)
        for split in ("val", "test") if args.split == "both" else (args.split,):
            rows = data.full_frames(split)
            partial = [r for r in data.rows.values()
                       if r["split"] == split and r.get("annotation_scope") == "outfit_cards"]
            if not rows and (args.camera or not partial):
                raise ValueError(f"No complete frames in {split}")
            if rows:
                results[split] = full(pipe, rows, args.dataset)
            if partial:
                results[f"{split}_cards"] = score_cards(pipe, partial, args.dataset)
            if args.camera:
                for key, ratio in (("upper22", 0.22), ("upper32", 0.32), ("half", None)):
                    results[f"{split}_{key}"] = score(pipe, camera_views(data, split, ratio))
    if args.external:
        results["external"] = external(pipe, args.external)
    return results


def worker(options, destination):
    from argparse import Namespace

    from asoul_vision.assets import digest as fingerprint
    from asoul_vision.pipeline import Pipeline

    args = Namespace(**json.loads(options.read_text("utf8")))
    for key in ("dataset", "clips", "external"):
        if getattr(args, key, None):
            setattr(args, key, Path(getattr(args, key)))
    manifest = verify_models(MODEL_DIR)
    inputs = {}
    if getattr(args, "clips", None):
        inputs["clips"] = fingerprint(args.clips)
    else:
        for path in ("annotations.jsonl", "training-partition.json", "splits/selection.json"):
            inputs[path] = fingerprint(args.dataset / path)
    if getattr(args, "external", None):
        inputs["external"] = fingerprint(args.external)
    pipe = Pipeline(cascade=not args.primary_only)
    providers = {"primary": pipe.joint.get_providers()[0], "detector": pipe.detector.model.get_providers()[0]}
    if pipe.reviewer:
        providers.update(
            review=pipe.reviewer.net.get_providers()[0],
            visibility=pipe.reviewer.specialist.net.get_providers()[0],
            confirm=pipe.detector.check.model.get_providers()[0],
        )
    if args.command == "benchmark":
        results = {"predict": benchmark(pipe, args.dataset, args.frames, args.warmup)}
    else:
        results = evaluate(args, pipe)
    write_json(destination, dict(inputs=inputs, models=manifest, providers=providers, results=results))


def differences(baseline, candidate):
    if baseline["inputs"] != candidate["inputs"]:
        raise ValueError("The evaluation inputs changed between the two runs")
    before, after = baseline["results"], candidate["results"]
    if set(before) != set(after):
        raise ValueError("Incompatible evaluation groups")
    values = {}
    for group, old in before.items():
        new = after[group]
        for key in ("frames", "annotated", "anchors", "people", "images"):
            if old.get(key) != new.get(key):
                raise ValueError(f"Different {key} for {group}")
        values[group] = {k: new.get(k, 0) - old.get(k, 0) for k in sorted(old.keys() | new.keys())}
    return values


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a new report path: {args.output}")
    if args.command != "benchmark" and not args.clips and (args.lag or args.frame_only or args.stride != 1):
        raise ValueError("Video replay options require --clips")
    if getattr(args, "clips", None) and args.split != "val":
        raise ValueError("Use either --clips or a still-image split")
    env = os.environ.copy()
    if args.provider != "auto":
        env["ZV_CPU"] = "1" if args.provider == "cpu" else "0"
        env["ZV_REQUIRE_CUDA"] = "1" if args.provider == "cuda" else "0"
    sets = (
        {"baseline": args.baseline, "candidate": args.candidate}
        if args.command == "compare"
        else {"run": args.models}
    )
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    report = {"settings": settings}
    with tempfile.TemporaryDirectory() as temp:
        options = Path(temp) / "options.json"
        write_json(options, settings)
        for tag, models in sets.items():
            models = models.resolve()
            if models.name != "models":
                raise ValueError("Use the models subdirectory of the chosen runtime root")
            output = Path(temp) / f"{tag}.json"
            env["ZV_HOME"] = str(models.parent)
            subprocess.run(
                [sys.executable, "-m", "asoul_vision.training.measure", str(options), str(output)],
                check=True,
                env=env,
            )
            report[tag] = json.loads(output.read_text("utf8"))
            print(tag, json.dumps(report[tag]["results"], ensure_ascii=False))
    if args.command == "compare":
        report["candidate_minus_baseline"] = differences(report["baseline"], report["candidate"])
        print("candidate_minus_baseline", json.dumps(report["candidate_minus_baseline"]))
    write_json(args.output, report)


if __name__ == "__main__":
    worker(Path(sys.argv[1]), Path(sys.argv[2]))
