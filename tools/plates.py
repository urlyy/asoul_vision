"""Write tiled thumbnail sheets for every approved outfit observation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps

WIDTH,HEIGHT,COLUMNS,ROWS=208,256,5,5
CAPACITY=COLUMNS*ROWS


def build_plates(dataset,destination,by):
    destination.mkdir(parents=True,exist_ok=True)
    def make(job):
        outfit,index,items=job
        rows=(len(items)+COLUMNS-1)//COLUMNS
        sheet=Image.new("RGB",(COLUMNS*WIDTH,rows*HEIGHT),"white")
        for j,(row,person) in enumerate(items):
            with Image.open(dataset/row["image"]) as f:
                image=ImageOps.exif_transpose(f).crop(person["box"]).convert("RGBA")
            with Image.open(dataset/person["mask"]) as mask:
                image.putalpha(mask.convert("L"))
            image.thumbnail((WIDTH-6,HEIGHT-6),Image.Resampling.LANCZOS)
            x=(j%COLUMNS)*WIDTH+(WIDTH-image.width)//2
            y=(j//COLUMNS)*HEIGHT+(HEIGHT-image.height)//2
            sheet.paste(image,(x,y),image)
        sheet.save(destination/f"{outfit}-{index}.webp",quality=83,method=4)
    jobs=[(outfit,i//CAPACITY,items[i:i+CAPACITY]) for outfit,items in sorted(by.items())
          for i in range(0,len(items),CAPACITY)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(make,jobs):pass
