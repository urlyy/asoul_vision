"""Select a trained framing checkpoint with the complete fixed validation split and desktop postprocessing."""

import argparse
import shutil
import tempfile
from pathlib import Path

from asoul_vision.assets import digest, write_json
from asoul_vision.detector import PersonDetector

from ..paths import parse_selection
from .evaluate import evaluate, selection_score
from .samples import Examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--models", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parse_selection(parser)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "selection.json").exists():
        raise ValueError(f"Choose a new output directory; {args.output} already contains a selection")
    data = Examples(args.dataset, args.selection)
    candidates = []
    for path in args.models:
        detector = PersonDetector(str(path.resolve()), size=640)
        measures = evaluate(detector, data, "val", lateral=True)
        candidates.append(
            dict(model=str(path), sha256=digest(path), validation=measures, score=selection_score(measures))
        )
    best = max(candidates, key=lambda c: c["score"])
    output = args.output / Path(best["model"]).name
    if output.exists():
        raise ValueError(f"Choose a new output directory; {output} already exists")
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        copy = Path(temp) / output.name
        shutil.copyfile(best["model"], copy)
        if digest(copy) != best["sha256"]:
            raise ValueError("Selected ONNX changed during validation")
        copy.replace(output)
    write_json(
        args.output / "selection.json",
        dict(
            candidates=candidates,
            selected=best["model"],
            sha256=best["sha256"],
            dataset=data.plan["annotations_sha256"],
            manifest=digest(args.selection),
        ),
    )
    write_json(args.output / "validation.json", best["validation"])
    print(f"Selected {best['model']} (validation {best['score']:.6f}, SHA256 {best['sha256']})")


if __name__ == "__main__":
    main()
