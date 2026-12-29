import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from asoul_vision.data import records, training_records
from asoul_vision.dataset.partition import assign_splits


class TrainingPartitionTest(unittest.TestCase):
    def test_multi_person_groups_are_indivisible_and_order_independent(self):
        def run(groups):
            rows = {k: dict(kind="frame", split="train", people=[dict(outfit_id=oid) for oid in "ab"])
                    for keys in groups for k in keys}
            rows["partial"]["annotation_scope"] = "outfit_cards"
            rows["sheet"]["kind"] = "sheet"
            assign_splits(rows, groups, set(rows), {})
            return {k: r["split"] for k, r in rows.items()}

        groups = [["a", "b"], ["c"], ["d"], ["partial"], ["sheet"]]
        splits = run(groups)
        self.assertEqual(splits, run([list(reversed(g)) for g in reversed(groups)]))
        self.assertEqual(splits["a"], splits["b"])
        self.assertEqual(splits["partial"], "train")
        self.assertEqual(splits["sheet"], "train")
        self.assertEqual({splits[k] for k in "acd"}, {"train", "val", "test"})

    def test_small_or_linked_sets_cannot_force_a_split(self):
        rows = {k: dict(kind="frame", split="train", people=[dict(outfit_id="rare")]) for k in "abc"}
        assign_splits(rows, [["a", "b"], ["c"]], set(rows), {})
        self.assertEqual({r["split"] for r in rows.values()}, {"train"})
        rows["b"]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "冻结"):
            assign_splits(rows, [["a", "b", "c"]], {"c"}, {})
        self.assertEqual(rows["a"]["split"], "train")
        self.assertEqual(rows["b"]["split"], "test")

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
