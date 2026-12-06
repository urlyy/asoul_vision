import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

MEMBERS = {"bella":"贝拉", "diana":"嘉然", "eileen":"乃琳", "fiona":"心宜", "gladys":"思诺"}
FEATURE_VERSION = "ccip384-dino224-box-torso-v1"


def records(dataset):
    with (Path(dataset) / "annotations.jsonl").open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def is_test_record(row, model):
    return (row["split"] == "test"
            and row["source"] not in model.get("evaluation_excluded_sources", ())
            and row["group"] not in model.get("evaluation_excluded_groups", ()))


def rgb(path):
    with Image.open(path) as source:
        oriented = ImageOps.exif_transpose(source)
        if "A" in oriented.getbands():
            base = Image.new("RGB", oriented.size, "white")
            base.paste(oriented, mask=oriented.getchannel("A"))
            return np.asarray(base)
        return np.asarray(oriented.convert("RGB"))


def key(record, person):
    raw = json.dumps([FEATURE_VERSION, record["id"], person["box"]], separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()
