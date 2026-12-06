"""Fit a compact outfit embedding with same-member, cross-recording triplets."""
import numpy as np
from .features import normalized


def whiten(features, labels, *, power=.75):
    size = features.shape[1]
    classes = np.unique(labels)
    covariance = np.zeros((size, size))
    for label in classes:
        group = features[labels == label]
        residual = group - group.mean(axis=0)
        covariance += residual.T @ residual / len(group)
    covariance /= len(classes)
    eig, basis = np.linalg.eigh(covariance)
    variance_floor = max(.15 * np.trace(covariance) / size, 1e-8)
    scale = (np.maximum(eig, 0) + variance_floor) ** (-power)
    return ((basis * scale) @ basis.T).astype("f4")


def fit_embedding(features, rows):
    """Initialize with discriminant directions, then learn a linear 96-D projection."""
    labels, inverse = np.unique(rows[:, 1], return_inverse=True)
    indices = [np.flatnonzero(inverse == i) for i in range(len(labels))]
    centers = np.stack([features[group].mean(0) for group in indices])
    center = centers.mean(0)
    whitening = whiten(features, rows[:, 1])
    # Preserve broad variation with PCA without using outfit labels for its directions.
    uncentered = features @ whitening
    _, directions = np.linalg.eigh(uncentered.T @ uncentered)
    compact = whitening @ directions[:, -96:]
    _, _, rotation = np.linalg.svd((centers - center) @ whitening, full_matrices=False)
    weights = rotation[:96].T.copy().astype("f4")
    original = weights.copy()
    embedded = normalized((features - center) @ whitening)
    prototypes = normalized(np.stack([embedded[group].mean(0) for group in indices]))
    similarity = prototypes @ prototypes.T
    owners = np.asarray([rows[group[0], 0] for group in indices])
    negatives = []
    valid = []
    scenes = rows[:, 3]
    for i, group in enumerate(indices):
        others = np.flatnonzero((owners == owners[i]) & (np.arange(len(labels)) != i))
        negatives.append(others[np.argsort(-similarity[i, others])[:8]])
        if len(others) and len(np.unique(scenes[group])) > 1:
            valid.append(i)
    if not valid:
        return center, whitening @ weights, compact

    rng = np.random.default_rng(20261206)
    momentum = np.zeros_like(weights)
    variance = np.zeros_like(weights)
    for step in range(1, 701):
        anchor, positive, negative = [], [], []
        for label in rng.choice(valid, 128):
            group = indices[label]
            index = rng.choice(group)
            view = rng.choice(group[scenes[group] != scenes[index]])
            hard = rng.choice(indices[rng.choice(negatives[label])])
            anchor.append(index)
            positive.append(view)
            negative.append(hard)
        a, b, c = embedded[anchor], embedded[positive], embedded[negative]
        gradient = triplet_gradient(a, b, c, weights) + .002 * (weights - original)
        momentum = .9 * momentum + .1 * gradient
        variance = .999 * variance + .001 * gradient * gradient
        mean = momentum / (1 - .9**step)
        scale = np.sqrt(variance / (1 - .999**step)) + 1e-6
        weights -= .0015 * mean / scale
    return center, whitening @ weights, compact


def triplet_gradient(anchor, positive, negative, weights):
    a, p, n = anchor @ weights, positive @ weights, negative @ weights
    a_unit, p_unit, n_unit = normalized(a), normalized(p), normalized(n)
    close = (a_unit * p_unit).sum(axis=1, keepdims=True)
    distant = (a_unit * n_unit).sum(axis=1, keepdims=True)
    active = ((distant - close + .24) > 0).astype("f4") / len(anchor)
    da = (n_unit - p_unit - a_unit * (distant - close)) * active
    dp = -(a_unit - p_unit * close) * active
    dn = (a_unit - n_unit * distant) * active
    return (
        anchor.T @ (da / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8))
        + positive.T @ (dp / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-8))
        + negative.T @ (dn / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8))
    )

