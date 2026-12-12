"""Compose an isolated full-gallery training set and an independent calibration split."""

import json
import tempfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

from ..data import training_records
from .partition import isolate, refresh_selection
from .sync import _commit, _copy, _json, _load, _path, _training_context, check_dataset


def _read(root, split, rows, sources, masks):
    try:
        check_dataset(root)
    except KeyError as exc:
        raise ValueError(f"Unknown class or missing dataset field in {root}: {exc}") from exc
    classes = set()
    for row in training_records(root):
        key = row["id"]
        if key in rows:
            raise ValueError(f"Image ID occurs in both training and calibration: {key}")
        if not row.get("reviewed") or not row["people"]:
            raise ValueError(f"Expected an approved image with annotations: {key}")
        if split == "val" and (row["kind"] != "frame" or row.get("annotation_scope") == "outfit_cards"):
            raise ValueError(f"Calibration requires fully annotated frames: {key}")
        row["split"] = split
        source = _path(root, row["image"])
        sources[key] = source
        row["image"] = f"images/{key}{source.suffix.lower()}"
        for person in row["people"]:
            if not person.get("mask"):
                raise ValueError(f"Missing foreground mask in {root}: {key}")
            classes.add((person["member"], person["outfit_id"]))
            for field in ("mask", "clothing_mask"):
                if person.get(field):
                    mask = _path(root, person[field])
                    # check_dataset verified that the filename stem is the content hash.
                    person[field] = f"masks/{mask.stem}.png"
                    masks[person[field]] = mask
        rows[key] = row
    if not classes:
        raise ValueError(f"Empty {split} dataset: {root}")
    return classes


def _metadata(dataset, rows):
    selection = _load(dataset / "splits/selection.json", {})
    selection = dict(
        version=1,
        exclude_from_fit={},
        train_replay=selection.get("train_replay", []),
        train_pose_cutouts=selection.get("train_pose_cutouts", []),
    )
    refresh_selection(selection, rows)
    selection["train_pose_cutouts"] = [
        entry
        for entry in selection["train_pose_cutouts"]
        if rows[entry["frame"]]["people"][entry["person"]].get("mask_kind") == "silhouette"
    ]
    context = _load(dataset / "splits/context.json", {})

    groups, overrides = {}, {}
    people = Counter()
    ordered = [rows[k] for k in sorted(rows)]
    for row in ordered:
        split = row["split"]
        people[split] += len(row["people"])
        if groups.setdefault(row["group"], split) != split:
            overrides[row["id"]] = split
    annotations = b"".join(
        (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for row in ordered
    )
    fingerprint = sha256(annotations).hexdigest()
    partition = _json(dict(version=2, annotations_sha256=fingerprint, groups=groups, image_overrides=overrides))
    selection.update(annotations_sha256=fingerprint, partition_sha256=sha256(partition).hexdigest())
    summary = dict(
        images=len(rows),
        people=sum(people.values()),
        splits=dict(Counter(r["split"] for r in ordered)),
        people_by_split=dict(people),
    )
    return summary, {
        "annotations.jsonl": annotations,
        "training-partition.json": partition,
        "splits/selection.json": _json(selection),
        "splits/reserved.json": _json({}),
        "splits/source.json": _json(dict(kind="composed")),
        "splits/context.json": _json(_training_context(context, rows, set())),
        "summary.json": _json(summary),
    }


def compose_dataset(dataset: Path, validation: Path, output: Path) -> dict:
    """Read two synchronized datasets, never editing either. The result has no test split."""
    dataset, validation = Path(dataset).resolve(), Path(validation).resolve()
    output = Path(output)
    if output.is_symlink() or output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output = output.resolve()
    if dataset == validation or any(output.is_relative_to(source) for source in (dataset, validation)):
        raise ValueError("Use distinct input datasets and keep the output outside both")
    rows, sources, masks = {}, {}, {}
    known = _read(dataset, "train", rows, sources, masks)
    unseen = _read(validation, "val", rows, sources, masks) - known
    if unseen:
        raise ValueError(f"Calibration labels absent from the training gallery: {sorted(unseen)}")
    # Check sheet foregrounds too. The original role and split of each new row are immutable here.
    probes = {key: dict(row, kind="frame") for key, row in rows.items()}
    if isolate(probes, sources, masks, held={}):
        conflicts = [key for key in rows if probes[key]["split"] != rows[key]["split"]]
        raise ValueError(f"Near-duplicate people across training and calibration: {conflicts[:5]}")
    summary, metadata = _metadata(dataset, rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "dataset"
        staged.mkdir()
        for key, source in sources.items():
            _copy(source, staged / rows[key]["image"])
        for name, mask in masks.items():
            _copy(mask, staged / name)
        _commit(staged, metadata)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)
    return dict(**summary, output=str(output))
