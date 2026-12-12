import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from asoul_vision.data import records, training_records


class TrainingPartitionTest(unittest.TestCase):
    def test_full_plan_supersedes_release_split_and_detects_a_stale_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = dict(id="held", source="BV002", group="group2", split="test")
            manifest = root/"annotations.jsonl"
            manifest.write_text(json.dumps(row)+"\n",encoding="utf8")
            plan = dict(groups={"group2":"val"},
                        annotations_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
            (root/"training-partition.json").write_text(json.dumps(plan),encoding="utf8")
            self.assertEqual(list(training_records(root)), [dict(row,split="val")])
            self.assertEqual(list(records(root)),[row])
            plan["image_overrides"] = {"held": "train"}
            (root/"training-partition.json").write_text(json.dumps(plan),encoding="utf8")
            self.assertEqual(list(training_records(root)), [dict(row,split="train")])
            manifest.write_text(json.dumps(dict(row,id="new"))+"\n",encoding="utf8")
            with self.assertRaisesRegex(ValueError,"Regenerate"):
                list(training_records(root))
