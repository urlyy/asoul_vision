import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


def records(dataset):
    with (Path(dataset) / "annotations.jsonl").open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def training_records(dataset, partition=None):
    """Use the pinned partition only when it describes this exact set of annotations."""
    partition = Path(partition) if partition else Path(dataset) / "training-partition.json"
    plan = json.loads(partition.read_text("utf8"))
    digest = hashlib.sha256((Path(dataset) / "annotations.jsonl").read_bytes()).hexdigest()
    if plan["annotations_sha256"] != digest:
        raise ValueError("Annotations changed. Regenerate the training partition with asoul dataset sync.")
    overrides = plan.get("image_overrides", {})
    for row in records(dataset):
        yield dict(row, split=overrides.get(row["id"], plan["groups"][row["group"]]))


def rgb(path):
    with Image.open(path) as source:
        oriented = ImageOps.exif_transpose(source)
        if "A" in oriented.getbands():
            base = Image.new("RGB", oriented.size, "white")
            base.paste(oriented, mask=oriented.getchannel("A"))
            return np.asarray(base)
        return np.asarray(oriented.convert("RGB"))
