"""Pair comparator invariants. Run in the environment from docs/training.md."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from asoul_vision.training.outfit.pair_proposals import (
    operating_points,
    raw_output,
    save_proposals,
)

if importlib.util.find_spec("torch"):
    import torch

    from asoul_vision.training.outfit.pair_features import (
        evaluation_views,
        training_views,
    )
    from asoul_vision.training.outfit.pair_train import (
        Compare,
        choose_branch,
        contrast,
        corrections,
        mine,
        pair_loss,
        stats,
    )
else:
    torch = None


CAL = operating_points(
    {"threshold": 4, "gap_weight": 0.5}, {"threshold": 2.5, "gap_weight": 0, "defer_below": 10}
)


class PairProposalTests(unittest.TestCase):
    def test_dynamic_review_settings_reject_invalid_and_keep_zero(self):
        self.assertEqual(CAL["gap_weight"], 0)
        with self.assertRaises(ValueError):
            operating_points(
                {"threshold": 1, "gap_weight": -1}, {"threshold": 2, "gap_weight": 0, "defer_below": 10}
            )

    def test_use_original_logits_exactly_once(self):
        def outputs(*names):
            return SimpleNamespace(get_outputs=lambda: [SimpleNamespace(name=name) for name in names])

        self.assertEqual(raw_output(outputs("reviewed_logits", "pair_logits")), "pair_logits")
        self.assertEqual(raw_output(outputs("pair_logits")), "pair_logits")
        self.assertEqual(raw_output(outputs("logits")), "logits")
        with self.assertRaises(ValueError):
            raw_output(outputs("reviewed_logits"))
        with self.assertRaises(ValueError):
            raw_output(outputs("logits", "embedding"))

    def test_defer_below_boundary_and_separate_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pairs = [["a", "one"], ["a", "two"]]
            base = np.array([[8.0, 4.0], [7.0, 4.0]])
            records = [("first", [0, 0, 2, 2]), ("second", [1, 1, 3, 3])]
            args = (pairs, records, base, np.zeros_like(base), [0, 1], [False, False], 2, "plan", CAL)
            with self.assertRaises(ValueError):
                save_proposals(root, "train", *args)
            save_proposals(root, "val", *args)
            with np.load(root / "val-boxes.npz") as data:
                np.testing.assert_array_equal(data["review"], [False, True])
                self.assertEqual(str(data["selection"]), "plan")
                self.assertEqual(str(data["split"]), "val")


@unittest.skipUnless(torch, "requires the optional training environment")
class PairCacheTests(unittest.TestCase):
    def test_selection_prefers_simple_comparator_on_ties_and_preserves_baseline(self):
        choices = {"pair": {"f1": 0.9}, "contrast": {"f1": 0.9}}
        self.assertEqual(choose_branch(choices, {"f1": 0.8}), "pair")
        self.assertIsNone(choose_branch(choices, {"f1": 0.9}))
        self.assertIsNone(choose_branch({}, {"f1": 0.8}))

    def test_reject_stale_proposals(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pairs = [["a", "one"], ["a", "two"]]
            scores = np.array([[3.0, 1.0]])
            save_proposals(root, "val", pairs, [("review", None)], scores, scores, [0], [False], 1, "plan", CAL)
            views, _, _ = evaluation_views(root, pairs, "val", "plan")
            self.assertEqual(views, [("review", None)])
            with self.assertRaises(ValueError):
                evaluation_views(root, pairs, "val", "other")
            with self.assertRaises(ValueError):
                evaluation_views(root, pairs[::-1], "val", "plan")

    def test_augmentations_are_grouped_with_their_training_person(self):
        rows = [dict(split="train", kind="sheet", people=[dict(member="a", outfit_id="one")])]
        _, _, meta = training_views(Path("."), rows, [["a", "one"]])
        np.testing.assert_array_equal(meta["first"], [True, False, False, False, False, False])
        np.testing.assert_array_equal(meta["origin"], np.zeros(6))
        with self.assertRaises(ValueError):
            training_views(Path("."), [dict(rows[0], split="val")], [["a", "one"]])


@unittest.skipUnless(torch, "requires the optional training environment")
class PairTrainingTests(unittest.TestCase):
    def test_candidate_order_cannot_reveal_the_positive(self):
        net = Compare(7, channels=8, width=4).eval()
        tokens, fg = torch.randn(3, 12, 8), torch.randn(3, 12)
        ids = torch.tensor([[0, 1, 2, 3, 4], [5, 3, 4, 2, 6], [6, 1, 2, 5, 4]])
        labels = torch.tensor([0, 5, 3])
        order = torch.tensor([2, 3, 4, 0, 1])
        score, logits, *_ = net(tokens, fg, ids)
        shuffled, logits2, *_ = net(tokens, fg, ids[:, order])
        torch.testing.assert_close(score[:, order], shuffled)
        torch.testing.assert_close(pair_loss(logits, ids, labels), pair_loss(logits2, ids[:, order], labels))
        torch.testing.assert_close(score.sum(1), torch.zeros(3))

    def test_contrast_excludes_self_and_singletons(self):
        z = torch.eye(4, requires_grad=True)
        loss = contrast(z, torch.arange(4))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        labels = torch.tensor([0, 0, 1, 1])
        self.assertLess(contrast(z[[0, 0, 1, 1]], labels), contrast(z, labels))

    def test_negatives_have_the_same_member_and_a_different_outfit(self):
        pairs = np.array([[str(member), str(k)] for member in range(2) for k in range(5)])
        train = dict(
            y=np.arange(10),
            first=np.ones(10, bool),
            pairs=pairs,
            x=torch.randn(10, 8, 4),
            mask=torch.zeros(10, 8),
        )
        _, y, ids = mine(train, "cpu")
        self.assertTrue((y[:, None] != ids[:, 1:]).all())
        self.assertTrue((y[:, None] // 5 == ids // 5).all())

    def test_review_cannot_change_a_confident_base_prediction(self):
        data = dict(
            y=np.array([0, 1, -1, -1]),
            bg=np.array([False, False, False, True]),
            total=2,
            b=np.array([[9.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]]),
            l=np.array([[0.0, 8.0], [0.0, 1.0], [0.0, 8.0], [0.0, 8.0]]),
            review=np.array([False, True, True, True]),
        )
        result = stats(data, CAL, np.array([[0.0, 2.0], [0.0, 0.0], [0.0, 0.0]]), 1.0)
        self.assertEqual(result["gained"], 1)
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["wrong"], 1)
        self.assertEqual(result["background"], 1)

    def test_no_boxes_deferred(self):
        network = Compare(5, channels=8, width=4)
        data = dict(
            y=np.array([0]),
            bg=np.array([False]),
            total=1,
            b=np.array([[9.0, 0.0, 0.0, 0.0, 0.0]]),
            l=np.zeros((1, 5)),
            review=np.array([False]),
            ids=torch.empty((0, 5), dtype=torch.long),
            pairs=list(range(5)),
        )
        values = corrections(network, data)
        self.assertEqual(values.shape, (0, 5))
        self.assertEqual(stats(data, CAL, values, 1.0), stats(data, CAL))
