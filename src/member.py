"""Member identification and a separate distance gate for unfamiliar people."""
import numpy as np
from .features import normalized


def fit_identity(features, labels):
    names, indices, counts = np.unique(labels, return_inverse=True, return_counts=True)
    design = np.column_stack((features, np.ones(len(features), np.float32)))
    weights = 1 / np.sqrt(counts[indices])
    design = design * weights[:, None]
    target = np.eye(len(names))[indices] * weights[:, None]
    regularizer = .008 * np.eye(design.shape[1])
    coef = np.linalg.solve(design.T @ design + regularizer, design.T @ target)
    return names, coef.astype("f4")


def scene_representatives(features, scenes, limit=64):
    reps = np.stack([normalized(features[scenes == scene].mean(0)) for scene in np.unique(scenes)])
    if len(reps) <= limit:
        return reps

    first = int(np.argmax(reps @ normalized(reps.mean(0))))
    selected = [first]
    closest = reps @ reps[first]
    for _ in range(1, limit):
        closest[selected] = np.inf
        index = int(np.argmin(closest))
        selected.append(index)
        closest = np.maximum(closest, reps @ reps[index])
    return reps[selected]


def fit_member(features, rows, appearance=None):
    members, coef = fit_identity(features, rows[:, 0])
    references = []
    owners = []
    for index, name in enumerate(members):
        take = rows[:, 0] == name
        refs = scene_representatives(features[take], rows[take, 3])
        references.extend(refs)
        owners.extend([index] * len(refs))
    model = dict(members=members, identity_coef=coef, member_refs=np.stack(references),
                 member_ref_owner=np.asarray(owners, dtype="i4"))
    if appearance is not None:
        _, model["appearance_identity_coef"] = fit_identity(appearance, rows[:, 0])
    return model


def member_scores(features, model):
    return features @ model["identity_coef"][:-1] + model["identity_coef"][-1]


def member_candidates(features, model):
    scores = member_scores(features, model)
    best = scores.argmax(axis=1)
    names = model["members"][best]
    confidence = scores[np.arange(len(scores)), best]
    if "member_refs" not in model:
        # v0.1 snapshots used the ridge score to decide acceptance.
        return names, confidence, confidence
    similarity = np.empty(len(features), np.float32)
    for member in np.unique(best):
        queries = best == member
        refs = model["member_refs"][model["member_ref_owner"] == member]
        scores = features[queries] @ refs.T
        k = min(3, len(refs))
        nearest = np.partition(scores, len(refs) - k, axis=1)[:, -k:]
        similarity[queries] = nearest.mean(axis=1)
    return names, confidence, similarity


def prescreen_members(similarity, model):
    return similarity >= float(model.get("member_prescreen", model["member_threshold"]))


def member_acceptance_score(names, similarity, appearance, model):
    if "appearance_identity_coef" not in model:
        return similarity
    coefficients = model["appearance_identity_coef"]
    logits = appearance @ coefficients[:-1] + coefficients[-1]
    predicted = np.searchsorted(model["members"], names)
    return similarity + .25 * logits[np.arange(len(names)), predicted]


def recognize_members(features, model, appearance=None):
    names, confidence, similarity = member_candidates(features, model)
    plausible = prescreen_members(similarity, model)
    scores = member_acceptance_score(names, similarity, appearance, model)
    return names, confidence, plausible & (scores >= float(model["member_threshold"]))


def choose_identity_threshold(rows, features, appearance, train, validation, target=.05):
    """Simulate a stranger by withholding that member from the recognition bank."""
    results = []
    for member in np.unique(rows[train, 0]):
        fold = train & (rows[:, 0] != member)
        if not fold.any():
            continue
        model = fit_member(features[fold], rows[fold], appearance[fold])
        names, _, similarity = member_candidates(features[validation], model)
        truth = rows[validation, 0]
        score = member_acceptance_score(names, similarity, appearance[validation], model)
        results.append((score, similarity >= .735, truth == member, names == truth))
    if not results:
        return .855
    scores, plausible, outsider, correct = (np.concatenate(arrays) for arrays in zip(*results))
    if not outsider.any():
        return .855
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    boundaries = np.r_[ranked[1:] != ranked[:-1], True]
    false = np.cumsum((plausible & outsider)[order]) / outsider.sum()
    accepted = np.cumsum((plausible & correct & ~outsider)[order])
    valid = np.flatnonzero(boundaries & (false <= target))
    if not len(valid):
        return float(np.nextafter(ranked[0], np.inf))
    return float(ranked[valid[accepted[valid].argmax()]])

