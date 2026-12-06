"""Incrementally cache features by image digest, box and encoder version."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import tempfile
import numpy as np
from .data import key, records, rgb
from .features import Encoders, prepare
from .palette import describe_palette


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def extract(dataset, cache, batch_size=8):
    dataset, cache = Path(dataset), Path(cache)
    rows = list(records(dataset))
    encoder = Encoders()
    def load_row(row):
        missing = [(key(row,p), p["box"]) for p in row["people"]
                   if not (cache / (key(row,p)+".npz")).exists()]
        if not missing:
            return []
        image = rgb(dataset / row["image"])
        return [(k, prepare(image[y:b, x:r])) for k,(x,y,r,b) in missing]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0,len(rows),32):
            items = [item for chunk in pool.map(load_row, rows[i:i+32]) for item in chunk]
            for j in range(0,len(items),batch_size):
                keys, prepared = zip(*items[j:j+batch_size])
                features = encoder.batch(prepared)
                for k,(identity,body) in zip(keys,zip(*features)):
                    save_npz(cache / (k+".npz"),identity=identity, body=body)
            if i % 320 == 0:
                print(f"Encoded {i}/{len(rows)} images", flush=True)


def load_features(dataset, cache):
    samples,identity,body = [],[],[]
    for row in records(dataset):
        for person in row["people"]:
            with np.load(Path(cache)/(key(row,person)+".npz"), allow_pickle=False) as item:
                identity.append(item["identity"])
                body.append(item["body"])
            samples.append((person["member"], person["outfit_id"], row["split"], row["group"]))
    return np.array(samples),np.stack(identity),np.stack(body)


def load_palettes(dataset, cache):
    """Compute the inexpensive palette only for newly approved or changed crops."""
    dataset, cache = Path(dataset), Path(cache)
    path = cache / "palettes-v1.npz"
    previous = {}
    if path.is_file():
        with np.load(path, allow_pickle=False) as archive:
            previous = dict(zip(archive["keys"], archive["palettes"]))

    def read(row):
        keys = [key(row, person) for person in row["people"]]
        if all(k in previous for k in keys):
            return [(k, previous[k]) for k in keys]
        image = rgb(dataset / row["image"])
        result = []
        for k, person in zip(keys, row["people"]):
            x, y, right, bottom = person["box"]
            profile = previous.get(k)
            if profile is None:
                profile = describe_palette(image[y:bottom, x:right])
            result.append((k, profile))
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [entry for batch in pool.map(read, records(dataset)) for entry in batch]
    keys, profiles = zip(*rows)
    features = np.stack(profiles)
    if len(previous) != len(keys) or any(k not in previous for k in keys):
        save_npz(path, keys=np.asarray(keys), palettes=features)
    return features
