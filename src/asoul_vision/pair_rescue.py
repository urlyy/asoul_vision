"""Confidence calculation shared by model calibration and inference."""

import numpy as np


def catalog_confidence(scores, gap_weight):
    """Catalog top logit and weighted lead over the runner-up, per detection."""
    top = np.partition(scores, -2, axis=1)[:, -2:]
    return top[:, 1] + gap_weight * (top[:, 1] - top[:, 0])
