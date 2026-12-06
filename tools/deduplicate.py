"""Propose duplicate outfit cards by comparing only the annotated person."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def describe(dataset, row):
    result = []
    with Image.open(dataset / row["image"]) as source:
        image = ImageOps.exif_transpose(source)
        for index, person in enumerate(row["people"]):
            crop = image.crop(person["box"]).convert("RGB")
            width, height = crop.size
            pixels = np.asarray(crop.resize((32, 44), Image.Resampling.BILINEAR), dtype=np.int16)
            with Image.open(dataset / person["mask"]) as source_mask:
                mask = source_mask.convert("L").resize((32, 44), Image.Resampling.BILINEAR)
                mask = np.asarray(mask) >= 128
            # Background pixels serve only as a constant during hash calculation.
            gray = Image.fromarray(np.where(mask[..., None], pixels, 127).astype("u1"))
            gray = np.asarray(gray.convert("L").resize((13, 12), Image.Resampling.BILINEAR))
            signature = (gray[:, 1:] > gray[:, :-1]).ravel()
            fine = pixels.astype("f4").mean(2)
            clarity = float(np.abs(np.diff(fine, axis=0)).mean() + np.abs(np.diff(fine, axis=1)).mean())
            result.append(dict(
                id=row["id"], index=index, member=person["member"], outfit=person["outfit_id"],
                source=row["source"], split=row["split"], kind=row["kind"],
                angle=person.get("angle", "未指定"), silhouette=person["mask_kind"]=="silhouette",
                pixels=pixels, mask=mask, signature=signature, aspect=width/height,
                quality=np.sqrt(width*height)*np.log1p(clarity),
            ))
    return result


def compact(card):
    return {key: card[key] for key in ("id", "index", "member", "outfit", "source", "split")}


def propose(dataset, rows, mode):
    groups = defaultdict(list)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for batch in pool.map(lambda row: describe(dataset, row), rows):
            for card in batch:
                groups[card["member"],card["outfit"]].append(card)
    print(f"Encoded {sum(map(len,groups.values()))} cards",flush=True)

    output = []
    limits = {"strict": (18, .89, 10., .13), "balanced": (28, .83, 15., .17),
              "broad": (35, .78, 20., .20)}
    hamming, overlap, colour, aspect = limits[mode]
    split_order = {"test": 0, "val": 1, "train": 2}
    for cards in groups.values():
        cards.sort(key=lambda c: (split_order[c["split"]], not c["silhouette"], -c["quality"], c["id"], c["index"]))
        signatures = np.stack([c["signature"] for c in cards])
        aspects = np.array([c["aspect"] for c in cards])
        sources = np.array([c["source"] for c in cards])
        solid = np.array([c["silhouette"] for c in cards])
        angles = np.array([c["angle"] for c in cards])
        keep = np.ones(len(cards), dtype=bool)
        for i, card in enumerate(cards):
            if not keep[i] or card["kind"]=="sheet":
                continue
            other = np.arange(i+1,len(cards))
            same_video = (sources[other]==card["source"]) & card["source"].startswith("BV")
            limit_hash = np.where(same_video,hamming,14)
            limit_aspect = np.where(same_video,aspect,.10)
            delta_aspect = np.abs(aspects[other]-card["aspect"])/np.maximum(aspects[other],card["aspect"])
            allowed_angle = (angles[other]==card["angle"]) | (angles[other]=="未指定") | (card["angle"]=="未指定")
            hash_distance = np.count_nonzero(signatures[other]!=signatures[i],axis=1)
            plausible = keep[other] & allowed_angle & (delta_aspect<=limit_aspect) & (hash_distance<=limit_hash)
            plausible &= same_video | (solid[other] & card["silhouette"])
            for pos in np.flatnonzero(plausible):
                j = other[pos]
                other_card = cards[j]
                if other_card["kind"]=="sheet":
                    continue
                intersection = card["mask"] & other_card["mask"]
                union = card["mask"] | other_card["mask"]
                mask_iou = float(intersection.sum()/max(1,union.sum()))
                if mask_iou < (overlap if same_video[pos] else .91):
                    continue
                if not intersection.any():
                    continue
                change = np.abs(card["pixels"] - other_card["pixels"])[intersection]
                difference = float(change.mean())
                colour_limit = colour if same_video[pos] and solid[i] and solid[j] else 8.
                if difference > colour_limit:
                    continue
                keep[j] = False
                output.append(dict(removed=compact(other_card), representative=compact(card),
                    same_recording=bool(same_video[pos]),
                    scores=dict(foreground_delta=difference, silhouette_iou=mask_iou,
                                hash_distance=int(hash_distance[pos]), aspect_change=float(delta_aspect[pos]))))
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=Path("dataset"))
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--report",type=Path,default=Path(".private/dedup-card-candidates.json"))
    parser.add_argument("--mode",choices=("strict","balanced","broad"),default="balanced")
    args=parser.parse_args()
    manifest=args.manifest or args.dataset/"annotations.jsonl"
    rows=[json.loads(line) for line in manifest.read_text("utf8").splitlines()]
    report=propose(args.dataset,rows,args.mode)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(f"{len(report)} candidate cards among {sum(len(row['people']) for row in rows)} cards")

