import json
import unittest
from collections import Counter
from pathlib import Path
import numpy as np
from src.data import MEMBERS, records
from src.recognition import match
from src.tracking import iou

ROOT=Path(__file__).resolve().parents[1]


class DatasetTests(unittest.TestCase):
    @unittest.skipUnless((ROOT/"dataset/annotations.jsonl").is_file(), "Requires extracted Release dataset")
    def test_manifest(self):
        outfits={o["id"]:o["member"] for o in json.loads((ROOT/"dataset/outfits.json").read_text("utf8"))}
        rows=list(records(ROOT/"dataset"))
        splits={}; sources={}; origins={}; counts=Counter()
        for r in rows:
            self.assertEqual(r["split"],splits.setdefault(r["group"],r["split"]))
            if r["source"].startswith("BV"):
                self.assertEqual(r["split"],sources.setdefault(r["source"],r["split"]))
            self.assertEqual(r["split"],origins.setdefault(r.get("origin_id",r["id"]),r["split"]))
            self.assertIn(r["kind"],("frame","sheet","approved_crop"))
            self.assertTrue(r["image"].startswith("images/"))
            self.assertNotIn("..",r["image"])
            for p in r["people"]:
                x,y,b,t=p["box"]
                self.assertTrue(0<=x<b<=r["width"] and 0<=y<t<=r["height"])
                self.assertIn(p["member"],MEMBERS)
                self.assertEqual(p["member"],outfits[p["outfit_id"]])
                self.assertTrue(p["mask"].startswith("masks/"))
                counts[r["kind"]]+=1
        summary=json.loads((ROOT/"dataset/summary.json").read_text("utf8"))
        self.assertEqual(counts,summary["people_by_kind"])
        self.assertEqual(len(rows),summary["images"])
        self.assertEqual(len({r["id"] for r in rows}),len(rows))

    def test_matching(self):
        names,best,margin=match(np.array([[.6,.8]]),np.array(["a","b"]))
        self.assertEqual(names[0],"b")
        self.assertAlmostEqual(margin[0],.2)
        self.assertEqual(iou([0,0,10,10],[0,0,10,10]),1)

    def test_pages_samples(self):
        media=ROOT/"site/media"
        data=json.loads((media/"catalog.json").read_text("utf8"))
        self.assertTrue(any(len(s["people"])>1 for s in data["samples"]))
        for s in data["samples"]:
            self.assertTrue((media/s["image"]).is_file() and (media/s["mask"]).is_file())
        for item in data["outfits"]:
            if item["count"]: self.assertTrue((media/item["preview"]).is_file())
            capacity=data["tiles"]["capacity"]
            expected=(item["count"]+capacity-1)//capacity
            for tile in range(expected):
                self.assertTrue((ROOT/"site/plates"/f"{item['id']}-{tile}.webp").is_file())
