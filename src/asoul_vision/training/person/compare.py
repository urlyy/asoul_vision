"""Compare detector predictions on exactly the same frames and person annotations."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from asoul_vision.assets import digest, write_json

from ..paths import parse_selection
from .evaluate import CAMERAS, area, intersection, score
from .samples import Examples


def paired_counts(baseline, candidate, members):
    return dict(
        both=len(members & baseline & candidate),
        baseline_only=len((members & baseline) - candidate),
        candidate_only=len((members & candidate) - baseline),
        neither=len(members - (baseline | candidate)),
    )


def summarize_pairs(frames):
    totals = Counter()
    for row in frames:
        totals.update(row)
    common, lost = totals["both"], totals["baseline_only"]
    gained, missed = totals["candidate_only"], totals["neither"]
    count = common + missed + lost + gained
    result = dict(
        frames=len(frames),
        truth=count,
        **totals,
        baseline_found=common + lost,
        candidate_found=common + gained,
        recall_difference_pp=100 * (gained - lost) / count,
    )
    # Resample original frames together, with both detectors' outcomes for all people on that frame.
    observations = np.array(
        [(row["candidate_only"] - row["baseline_only"], sum(row.values())) for row in frames]
    )
    rng = np.random.default_rng(61127)
    differences = []
    for _ in range(20):
        sample = rng.integers(len(frames), size=(100, len(frames)))
        sums = observations[sample].sum(axis=1)
        differences.extend(100 * sums[:, 0] / np.maximum(sums[:, 1], 1))
    result["paired_frame_bootstrap_95pct_pp"] = np.percentile(differences, [2.5, 97.5]).tolist()
    return result


def compare(examples, baseline, candidate, split):
    if set(baseline) != set(candidate):
        raise ValueError("Prediction files contain different frames")
    canonical = {row["id"] for row in examples.full_frames(split)}
    review = set(examples.plan["test_pose_frames" if split == "test" else "validation_pose_frames"])
    closeups = {(p["frame"], p["person"]) for p in examples.plan["test_camera_closeups"]}
    if canonical != {k for k, row in baseline.items() if "full" in row}:
        raise ValueError("The natural predictions do not match the requested dataset split")
    if review != {k for k, row in baseline.items() if "reviewed_pose" in row}:
        raise ValueError("The reviewed pose records do not match the dataset")

    comparisons = defaultdict(list)
    scene_totals = defaultdict(lambda: [Counter(), Counter()])
    by_frame = {}
    for rid, b_row in baseline.items():
        c_row = candidate[rid]
        if set(b_row) != set(c_row):
            raise ValueError(f"Prediction files contain different camera views for {rid}")
        result = {}
        for view in ("full", *CAMERAS, "reviewed_pose", "sideways"):
            if view not in b_row:
                continue
            if view in CAMERAS:
                if (
                    b_row[view]["camera"] != c_row[view]["camera"]
                    or b_row[view]["truth"] != c_row[view]["truth"]
                ):
                    raise ValueError(f"Different virtual camera for {rid}")
                truth = b_row[view]["truth"]
                first, second = b_row[view]["detections"], c_row[view]["detections"]
                key = "half_camera" if view == "half" else view
            elif view == "sideways":
                if b_row["truth"] != c_row["truth"]:
                    raise ValueError(f"Different sideways person for {rid}")
                truth, first, second = b_row["truth"], b_row[view], c_row[view]
                key = "sideways_camera"
            else:
                truth = [p["box"] for p in examples.rows[rid]["people"]]
                first, second = b_row[view], c_row[view]
                key = "full" if view == "full" else "reviewed_floor_and_seated"
            groups = {key: set(range(len(truth)))}
            if view == "full" and len(truth) >= 2:
                groups["people_in_multi_person_frames"] = set(range(len(truth)))
                groups["overlapping_people"] = {
                    i
                    for i, a in enumerate(truth)
                    if any(
                        i != j and intersection(a, b) >= 0.15 * min(area(a), area(b))
                        for j, b in enumerate(truth)
                    )
                }
            if view == "full":
                groups["reviewed_closeups"] = {i for i in range(len(truth)) if (rid, i) in closeups}
            stats, memberships = [], []
            for index, predictions in enumerate((first, second)):
                counts = Counter()
                members = score(counts, predictions, truth)
                memberships.append(members)
                stats.append(
                    dict(
                        truth=len(truth),
                        predicted=counts["predicted"],
                        found_indices=sorted(members),
                        unmatched_predictions=counts["predicted"] - len(members),
                        duplicates=counts["duplicates"],
                    )
                )
                scene_totals[key][index].update(counts)
            for group, members in groups.items():
                if members:
                    comparisons[group].append(paired_counts(*memberships, members))
            result[view] = dict(baseline=stats[0], candidate=stats[1])
        by_frame[rid] = result
    summaries = {group: summarize_pairs(frames) for group, frames in comparisons.items()}
    for group, totals in scene_totals.items():
        for role, counts in zip(("baseline", "candidate"), totals):
            summaries[group][f"{role}_unmatched_predictions"] = counts["predicted"] - counts["found"]
            summaries[group][f"{role}_duplicates"] = counts["duplicates"]
    return summaries, by_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--baseline", type=Path, required=True, help="JSON from evaluate --predictions")
    parser.add_argument("--candidate", type=Path, required=True, help="JSON from evaluate --predictions")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--by-frame", type=Path)
    args = parse_selection(parser)
    data = Examples(args.dataset, args.selection)
    sizes, frames = compare(
        data,
        json.loads(args.baseline.read_text("utf8")),
        json.loads(args.candidate.read_text("utf8")),
        args.split,
    )
    report = dict(
        dataset=data.plan["annotations_sha256"],
        split=args.split,
        threshold=0.5,
        baseline_predictions_sha256=digest(args.baseline),
        candidate_predictions_sha256=digest(args.candidate),
        slices=sizes,
    )
    write_json(args.output, report)
    if args.by_frame:
        write_json(args.by_frame, frames)
    print(json.dumps(sizes, indent=2))


if __name__ == "__main__":
    main()
