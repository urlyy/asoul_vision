"""Check optional user-supplied regression frames against frozen visible person extents."""

import argparse
import json
from pathlib import Path

from asoul_vision.assets import digest, write_json
from asoul_vision.data import rgb
from asoul_vision.detector import PersonDetector
from asoul_vision.tracking import iou

from .evaluate import area, intersection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.manifest or args.dataset / "splits/regressions.json").read_text("utf8"))
    files = {digest(path): path for path in args.images}
    detector = PersonDetector(str(args.model.resolve()), size=640)
    detector.threshold = 0.5
    results = []
    for frame in manifest["frames"]:
        key = frame["sha256"]
        if key not in files:
            raise ValueError(f"Supply the original {frame['pose']} image with SHA256 {key}")
        pixels = rgb(files[key])
        if list(pixels.shape[1::-1]) != frame["size"]:
            raise ValueError(f"Unexpected dimensions in {files[key]}")
        truth = frame["visible_extent"]
        boxes = detector.boxes(pixels)
        coverage = [intersection(box, truth) / area(truth) for box, _ in boxes]
        overlaps = [iou(box, truth) for box, _ in boxes]
        passed = (
            len(boxes) == 1
            and coverage[0] >= manifest["minimum_reference_coverage"]
            and overlaps[0] >= manifest["minimum_iou"]
        )
        results.append(
            dict(
                pose=frame["pose"],
                sha256=key,
                reference=truth,
                boxes=boxes,
                extent_coverage=coverage,
                extent_iou=overlaps,
                passed=passed,
            )
        )
    report = dict(
        model_sha256=digest(args.model),
        threshold=0.5,
        frames=results,
        passed=all(row["passed"] for row in results),
    )
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
