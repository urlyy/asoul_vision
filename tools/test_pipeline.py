"""End-to-end test on the complete, held-out recording frames."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import is_test_record, records, rgb
from src.tracking import iou
from src.pipeline import Pipeline


def test_pipeline(dataset, snapshot):
    pipeline=Pipeline(snapshot)
    known=set(pipeline.model["ref_labels"])
    totals=dict(images=0,annotated=0,detected=0,visible=0,matched=0,member_correct=0,
                known=0,known_joint_correct=0,unknown=0,unknown_wrong_name=0)
    for row in records(dataset):
        if not is_test_record(row,pipeline.model) or row["kind"]!="frame" or row.get("annotation_scope")=="outfit_cards": continue
        gt=row["people"]
        pred=pipeline.predict(rgb(dataset/row["image"]), include_rejected=True)
        totals["images"]+=1
        totals["annotated"]+=len(gt)
        totals["detected"]+=len(pred)
        totals["visible"]+=sum(p["member"] is not None for p in pred)
        totals["known"]+=sum(p["outfit_id"] in known for p in gt)
        totals["unknown"]+=sum(p["outfit_id"] not in known for p in gt)
        pairs=sorted(((iou(a["box"],b["box"]),i,j) for i,a in enumerate(gt) for j,b in enumerate(pred)),reverse=True)
        matched_g=set();matched_p=set()
        for overlap,i,j in pairs:
            if overlap<.5:break
            if i in matched_g or j in matched_p: continue
            matched_g.add(i);matched_p.add(j)
            g,p=gt[i],pred[j]
            correct=p["member"]==g["member"]
            totals["matched"]+=1
            totals["member_correct"]+=int(correct)
            totals["known_joint_correct"]+=int(correct and p["outfit_id"]==g["outfit_id"])
            totals["unknown_wrong_name"]+=int(g["outfit_id"] not in known and p["outfit_id"] is not None)
    return totals


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=Path("dataset"))
    p.add_argument("--snapshot",type=Path,default=Path(".private/evaluation.npz"))
    a=p.parse_args()
    print(json.dumps(test_pipeline(a.dataset,a.snapshot),indent=2))
