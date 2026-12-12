"""CPU-only visibility regression tests. No pretrained model or dataset required."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from asoul_vision.training.outfit import GRID, SIDE

if importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"):
    import torch
    from torch import nn

    from asoul_vision.training.outfit import visibility as v
else:
    torch = None


@unittest.skipUnless(torch, "requires the optional training environment")
class VisibilityTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)

    def test_camera_views_keep_labels_and_require_a_visible_silhouette(self):
        image = np.zeros((220, 100, 3), np.uint8)
        image[10:210, 30:70, 0] = 255
        person = dict(box=[10, 10, 90, 210], mask="a", member="a", outfit_id="red")
        row = dict(image="frame", height=220, people=[person, dict(person, box=[10, 0, 90, 200])])
        mask = np.zeros((SIDE, SIDE), np.uint8)
        mask[:, SIDE // 4 : 3 * SIDE // 4] = 255
        self.enterContext(patch.object(v, "rgb", return_value=image))
        self.enterContext(patch.object(v, "patch_mask", return_value=mask))
        args = Path("."), [row], {("a", "red"): 7}, 5
        pixels, labels, masks, mode, tall = v.prepare(*args, False)
        self.assertEqual(labels.tolist(), [7] * 5)
        self.assertEqual(tall.tolist(), [True, False, False, False, False])
        self.assertEqual(mode.tolist(), [0, 1, 1, 2, 0])
        self.assertTrue((pixels[1:4, :, :, 0] == 255).all() and (masks[1:4] == 255).all())
        self.assertEqual(v.prepare(*args, True)[3].tolist(), [0, 1, 2, 0])
        mask.fill(0)
        self.assertEqual(v.prepare(*args, False)[3].tolist(), [0, 0])

    def test_visible_masks_follow_turns_occlusion_and_attention_erasure(self):
        draws = torch.tensor([0.1, 0.1, 0.25, 0.45, 0.60, 0.70, 0.95, 0.95, 0.1])
        n = len(draws)
        masks = torch.full((n, SIDE, SIDE), 255, dtype=torch.uint8)
        masks[4:6, SIDE // 2 :] = 0
        masks[4:6, :, SIDE // 2 :] = 0
        pixels = torch.zeros(n, SIDE, SIDE, 3, dtype=torch.uint8)
        pixels[..., 0] = masks
        pixels[0, SIDE * 3 // 4 :] = 0
        pixels[1, :, :, :] = torch.tensor([0, 255, 0])
        pixels[3, :, ::2] = 0
        mode = torch.tensor([0] * (n - 1) + [1])
        upright = torch.tensor([True, False] + [True] * (n - 2))
        previous = torch.zeros(n, GRID, GRID)
        previous[6, 3, 8] = 1
        originals = [a.clone() for a in (pixels, masks, mode, previous)]
        # Fix the augmentation choices and use neutral gain. Keep affine jitter.
        choices = iter([draws])

        def sample(*size, **kwargs):
            return next(choices, torch.full(size, 0.5, **kwargs))

        with patch.object(torch, "rand", side_effect=sample):
            x, alpha, modes = v.augment(pixels, masks, mode, upright, previous)
        self.assertEqual(modes.tolist(), [2, 0, 3, 4, 4, 4, 3, 0, 1])
        self.assertEqual(x.dtype, torch.uint8)
        self.assertEqual(alpha.shape, (n, GRID * GRID))
        self.assertTrue(((alpha >= 0) & (alpha <= 1)).all())
        a = alpha.reshape(n, GRID, GRID)
        self.assertTrue((x[0, :, :, 0] == 255).all())
        self.assertEqual(x[2, 0, 0].tolist(), [0, 255, 0])
        self.assertEqual((a[2, 0, 0].item(), a[2, 0, -1].item()), (0.0, 1.0))
        self.assertLess(x[3, :, :, 0].float().std(), 40)
        self.assertEqual((a[4, -2, 1].item(), a[5, 1, -2].item()), (1.0, 1.0))
        pooled = v.F.avg_pool2d(x[4:6, :, :, 0].float() / 255, SIDE // GRID)
        torch.testing.assert_close(pooled, a[4:6], atol=0.003, rtol=0)
        self.assertEqual((a[6, 3, 8].item(), a[7, 3, 8].item()), (0.0, 1.0))
        for original, current in zip(originals, (pixels, masks, mode, previous)):
            torch.testing.assert_close(original, current)

    def test_attention_and_conditioned_residual_preserve_initial_predictions(self):
        encoder = nn.Module()
        encoder.config = SimpleNamespace(
            model_type="dinov3_vit",
            patch_size=SIDE // GRID,
            hidden_size=768,
            num_hidden_layers=12,
            num_register_tokens=4,
        )
        encoder.rope_embeddings = lambda x: (torch.zeros(1), torch.zeros(1))
        with patch("asoul_vision.training.outfit.model.AutoModel.from_pretrained", return_value=encoder):
            net = v.VisibilityExpert(None, [("a", "red"), ("a", "blue"), ("b", "gold")]).eval()
        cls, patches = torch.randn(2, 768), torch.randn(2, GRID * GRID, 768)
        self.enterContext(patch.object(net, "encode", return_value=(cls, patches)))
        with torch.no_grad():
            net.parts.weight.zero_()
            base, fg = net.classify(cls, patches)
            scores, _, attention, views, identity = net.details(None)
            torch.testing.assert_close(scores, base)
            self.assertEqual(identity.shape, (2, 2))
            weights = fg.sigmoid()
            expected = weights / weights.sum(1, keepdim=True)
            torch.testing.assert_close(attention, expected[:, None].expand(-1, 6, -1))
            offsets = torch.arange(15.0).reshape(5, 3)
            net.residual.bias.copy_(offsets.flatten())
            torch.testing.assert_close(net(None), base + views.softmax(1) @ offsets)

    def test_empty_neighbour_is_not_an_occlusion(self):
        masks = torch.zeros(2, SIDE, SIDE, dtype=torch.uint8)
        masks[1] = 255
        with patch.object(torch, "rand", side_effect=lambda *size, **kw: torch.full(size, 0.25, **kw)):
            _, _, modes = v.augment(
                masks[..., None].expand(-1, -1, -1, 3),
                masks,
                torch.zeros(2, dtype=torch.long),
                torch.zeros(2, dtype=torch.bool),
                torch.zeros(2, GRID, GRID),
            )
        self.assertEqual(modes.tolist(), [0, 0])

    def test_training_gradients_downweight_partial_views_and_exclude_other_members(self):
        # Probe fit's actual loss, including the second-epoch ranking term.
        pairs = [("a", "red"), ("a", "blue"), ("b", "gold")]
        batches = []

        class Probe(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Module()
                self.encoder.layer, self.encoder.norm = nn.ModuleList(), nn.Identity()
                self.head = nn.Linear(1, 3)
                for key in ("foreground", "parts", "patches", "neck", "view", "identity", "residual"):
                    setattr(self, key, nn.Identity())

            def details(self, pixels):
                n = len(pixels)
                logits = torch.tensor([[0.0, 1.0, 4.0]]).repeat(n, 1).requires_grad_()
                fg = torch.zeros(n, GRID * GRID, requires_grad=True)
                att = torch.rand(n, 6, GRID * GRID, requires_grad=True)
                views = torch.zeros(n, 5, requires_grad=True)
                identities = torch.zeros(n, 2, requires_grad=True)
                batches.append((pixels, logits, fg, att, views, identities))
                return logits, fg, att, views, identities

            def forward(self, pixels):
                return v.F.one_hot(pixels[:, 0], 3).float()

        def inputs(*args):
            labels = torch.tensor([0, 0, 0, 2])
            modes = torch.tensor([0, 1, 3 if args[-1] else 2, 0])
            return torch.stack([labels, modes], 1), labels, torch.zeros(4, GRID * GRID), modes, modes == 0

        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(v, "digest", return_value="hash"))
        self.enterContext(patch.object(v, "read_splits", return_value=([], [])))
        self.enterContext(patch.object(v, "VisibilityExpert", return_value=Probe()))
        self.enterContext(patch.object(v, "prepare", side_effect=inputs))
        self.enterContext(patch.object(v, "augment", side_effect=lambda x, a, mode, *_: (x, a, mode)))
        self.enterContext(
            patch.object(
                torch,
                "load",
                return_value=dict(pairs=pairs, state={}, backbone_sha256="hash", config_sha256="hash"),
            )
        )
        self.addCleanup(v.cv2.setNumThreads, v.cv2.getNumThreads())
        with patch("builtins.print"):
            v.fit(
                SimpleNamespace(
                    dataset=root,
                    selection=root,
                    backbone=root,
                    initial=root,
                    output=root,
                    seed=7,
                    batch=8,
                    epochs=2,
                    device="cpu",
                )
            )
        self.assertEqual(len(batches), 2)
        self.assertTrue((root / "best.pt").is_file())
        for epoch, (pixels, logits, *auxiliary) in enumerate(batches, 1):
            y, mode = pixels.T
            trust = torch.tensor([1.0, 0.18, 1.0, 0.7, 1.0])[mode]
            gradient = logits.detach().softmax(1) - v.F.one_hot(y, 3)
            if epoch == 2:
                gradient[y == 0] += torch.tensor([-0.1, 0.1, 0.0])
            torch.testing.assert_close(logits.grad, gradient * trust[:, None] / len(y))
            for head in auxiliary:
                self.assertTrue(torch.isfinite(head.grad).all() and head.grad.abs().sum() > 0)
