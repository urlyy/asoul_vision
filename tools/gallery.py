"""Build the Pages catalog and small aligned preview layers from the dataset."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from PIL import Image, ImageOps
from plates import build_plates, CAPACITY, COLUMNS, WIDTH, HEIGHT


def build(dataset=Path("dataset"), destination=Path("site/media")):
    rows=[json.loads(l) for l in (dataset/"annotations.jsonl").read_text("utf8").splitlines()]
    catalog=json.loads((dataset/"outfits.json").read_text("utf8"))
    destination.mkdir(parents=True,exist_ok=True)
    by=defaultdict(list)
    for row in rows:
        for p in row["people"]:
            by[p["outfit_id"]].append((row,p))
    for item in catalog:
        items=by[item["id"]]
        item.update(count=len(items), sources=len({r["group"] for r,p in items}),
                    image_sources=[r["source"] if r["source"].startswith("BV") else
                                   r.get("original_name", Path(r["image"]).name) for r, _ in items],
                    splits=dict(Counter(r["split"] for r,p in items)))
        if not items: continue
        def score(pair):
            row,p=pair
            x,y,r,b=p["box"]
            return (row["source"]=="reference-sheet", min(r-x,b-y), -len(row["people"]))
        row,p=max(items,key=score)
        with Image.open(dataset/row["image"]) as source:
            original=ImageOps.exif_transpose(source).convert("RGBA")
            crop=original.crop(p["box"])
        with Image.open(dataset/p["mask"]) as mask:
            crop.putalpha(mask.convert("L"))
        crop.thumbnail((240,290))
        card=Image.new("RGB",(256,300),(234,232,226))
        card.paste(crop,((256-crop.width)//2,(300-crop.height)//2),crop)
        item["preview"]=item["id"]+".webp"
        card.save(destination/item["preview"],quality=85)
    # Large, legible people across several independent recordings.
    samples=[]; used=set()
    for n in [5,3,2,1]:
        candidates=[r for r in rows if len(r["people"])==n and r["source"].startswith("BV")
                    and r.get("annotation_scope")!="outfit_cards"]
        candidates.sort(key=lambda r:-sum(min(p["box"][2]-p["box"][0],p["box"][3]-p["box"][1]) for p in r["people"]))
        for row in candidates:
            if row["group"] in used: continue
            used.add(row["group"])
            with Image.open(dataset/row["image"]) as source: im=ImageOps.exif_transpose(source).convert("RGB")
            im.thumbnail((1040,640))
            basename="scene-"+str(len(samples)+1)
            im.save(destination/(basename+".webp"),quality=86)
            coords=[]; overlay=Image.new("RGBA",im.size)
            for i,p in enumerate(row["people"]):
                x,y,b,r=p["box"]; sx=im.width/row["width"]; sy=im.height/row["height"]
                box=[round(x*sx),round(y*sy),round(b*sx),round(r*sy)]
                with Image.open(dataset/p["mask"]) as mask:
                    tile=Image.new("RGBA",(box[2]-box[0],box[3]-box[1]),(30,178,154,0))
                    tile.putalpha(mask.convert("L").resize(tile.size).point(lambda v:round(v*.48)))
                    overlay.alpha_composite(tile,(box[0],box[1]))
                coords.append(dict(member=p["member"],outfit_id=p["outfit_id"],box=box,mask_kind=p["mask_kind"]))
            overlay.save(destination/(basename+"-mask.png"))
            samples.append(dict(image=basename+".webp",mask=basename+"-mask.png",id=row["id"],source=row["source"],width=im.width,height=im.height,people=coords))
            break
    result=dict(version="0.1.0", images=len(rows), people=sum(len(r["people"]) for r in rows),
                outfits=catalog, samples=samples,
                tiles=dict(capacity=CAPACITY,columns=COLUMNS,width=WIDTH,height=HEIGHT))
    build_plates(dataset,destination.parent/"plates",by)
    (destination/"catalog.json").write_text(json.dumps(result,ensure_ascii=False,separators=(",",":")),encoding="utf8")


if __name__=="__main__":
    build()
