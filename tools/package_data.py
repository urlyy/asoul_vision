"""Package only manifest-referenced files into independently extractable ZIPs."""
import argparse
import heapq
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED


MAX_ASSET_SIZE = 2 * 1024**3 - 1


def pack(dataset, dest, limit):
    rows = [json.loads(line) for line in (dataset / "annotations.jsonl").read_text("utf8").splitlines()]
    names = dict.fromkeys(("annotations.jsonl", "outfits.json", "summary.json", "novel.json"))
    for row in rows:
        names[row["image"]] = None
        for person in row["people"]:
            for key in ("mask", "clothing_mask"):
                if key in person:
                    names[person[key]] = None
    sources = {f"dataset/{name}": dataset / name for name in names}

    # ZIP_STORED makes the payload size predictable. Reserve space for entry
    # headers, Zip64 metadata and the end-of-directory record.
    capacity = limit - 128
    entries = sorted(((source.stat().st_size + 128 + 2 * len(name.encode("utf8")), name)
                      for name, source in sources.items()), reverse=True)
    if entries[0][0] > capacity:
        raise ValueError(f"File exceeds the volume limit: {entries[0][1]}")
    total = sum(size for size, _ in entries)
    count = (total + capacity - 1) // capacity
    while True:
        batches = [[] for _ in range(count)]
        loads = [(0, index) for index in range(count)]
        for size, name in entries:
            used, index = heapq.heappop(loads)
            if used + size > capacity:
                count += 1
                break
            batches[index].append(name)
            heapq.heappush(loads, (used + size, index))
        else:
            break

    dest.mkdir(parents=True, exist_ok=True)
    for i, batch in enumerate(batches, 1):
        target = dest / f"dataset-{i:02d}-of-{count:02d}.zip"
        temporary = target.with_suffix(".tmp")
        try:
            with ZipFile(temporary, "w", ZIP_STORED, allowZip64=True) as archive:
                for name in batch:
                    archive.write(sources[name], name)
            if temporary.stat().st_size > limit:
                raise ValueError(f"Archive exceeds the volume limit: {target.name}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        print(target, flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=Path("dataset"))
    p.add_argument("--output",type=Path,default=Path("dist"))
    p.add_argument("--mib", type=int, help="Use a smaller per-volume limit for local builds")
    a=p.parse_args()
    if a.mib is not None and not 1 <= a.mib < 2048:
        p.error("--mib must be between 1 and 2047")
    pack(a.dataset, a.output, MAX_ASSET_SIZE if a.mib is None else a.mib * 1024**2)
