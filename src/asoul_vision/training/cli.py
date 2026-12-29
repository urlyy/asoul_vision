"""Command-line interface for training, independent evaluation and manual model selection."""

import argparse
from pathlib import Path

from asoul_vision.assets import MODEL_DIR


def parser():
    root = argparse.ArgumentParser(prog="asoul", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train a new candidate without touching active models")
    train.add_argument("--dataset", type=Path, default=Path("dataset"))
    train.add_argument("--output", type=Path, required=True, help="New run directory")
    train.add_argument(
        "--detectors", type=Path, default=MODEL_DIR, help="Directory containing the incumbent n and s graphs"
    )
    train.add_argument(
        "--initial-n", type=Path, help="Optional YOLO26n continuation checkpoint, requires --initial-s"
    )
    train.add_argument(
        "--initial-s", type=Path, help="Optional YOLO26s continuation checkpoint, requires --initial-n"
    )
    train.add_argument("--base-backbone", type=Path, required=True, help="DINOv3 ViT-B/16 directory")
    train.add_argument("--large-backbone", type=Path, required=True, help="DINOv3 ViT-L/16 directory")
    train.add_argument("--initial-outfits", type=Path,
                       help="B/L run to fine-tune after adding training examples with unchanged class IDs")
    train.add_argument(
        "--external", type=Path, nargs="+", default=[], help="Reviewed train-side negative manifests"
    )
    train.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    for name, default in (
        ("epochs", 16),
        ("pair-epochs", 16),
        ("visibility-epochs", 7),
        ("detector-epochs", 8),
        ("base-batch", 28),
        ("large-batch", 12),
        ("visibility-batch", 24),
        ("feature-batch", 16),
    ):
        train.add_argument("--" + name, type=int, default=default)
    train.add_argument("--base-error", type=float, default=0.018)
    train.add_argument("--review-error", type=float, default=0.012)
    train.add_argument("--background-rate", type=float, default=0.02)
    train.add_argument("--defer-below", type=float, default=10.0)
    train.add_argument("--through", help="Stop after a named stage (see --dry-run)")
    train.add_argument("--resume", action="store_true", help="Check inputs and skip completed stages")
    train.add_argument(
        "--dry-run", action="store_true", help="Print commands without executing or creating files"
    )
    for name, help_text in (
        ("evaluate", "Evaluate Pipeline or replay annotated Live clips"),
        ("compare", "Evaluate two complete model sets on identical inputs"),
        ("benchmark", "Time warmed-up Pipeline.predict calls on real validation frames"),
    ):
        p = commands.add_parser(name, help=help_text)
        p.add_argument("--dataset", type=Path, default=Path("dataset"))
        p.add_argument("--output", type=Path, required=True, help="New JSON report")
        p.add_argument("--provider", choices=("auto", "cpu", "cuda"), default="auto")
        p.add_argument("--primary-only", action="store_true", help="Disable secondary model checks")
        if name == "compare":
            p.add_argument("--baseline", type=Path, default=MODEL_DIR)
            p.add_argument("--candidate", type=Path, required=True)
        else:
            p.add_argument("--models", type=Path, default=MODEL_DIR)
        if name == "benchmark":
            p.add_argument("--frames", type=int, default=32)
            p.add_argument("--warmup", type=int, default=3)
        else:
            p.add_argument("--split", choices=("val", "test", "both"), default="val")
            mode = p.add_mutually_exclusive_group()
            mode.add_argument("--camera", action="store_true", help="Also measure upper-body crops")
            mode.add_argument("--clips", type=Path, help="Replay the annotated clip manifest instead of stills")
            p.add_argument(
                "--stride", type=int, default=1, help="For clips only, always retaining anchor frames"
            )
            p.add_argument("--lag", action="store_true", help="Delay predictions by one sample in video replay")
            p.add_argument(
                "--frame-only", action="store_true", help="Disable temporal outfit and weak-box recovery"
            )
            p.add_argument(
                "--external", type=Path, help="JSON array of held-out image paths for unknown rejection"
            )
    promote = commands.add_parser("promote", help="Check a candidate, or explicitly install it with backup")
    promote.add_argument("--candidate", type=Path, required=True)
    promote.add_argument("--models", type=Path, default=MODEL_DIR, help="Active models directory")
    promote.add_argument("--backup", type=Path, help="New directory to receive the old model set")
    promote.add_argument(
        "--apply", action="store_true", help="Install after backup. Default is a read-only check."
    )
    return root


def main(argv: list[str]) -> int | None:
    args = parser().parse_args(argv)
    if args.command == "train":
        from .workflow import run
    elif args.command == "promote":
        from .promote import run
    else:
        from .measure import run
    run(args)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
