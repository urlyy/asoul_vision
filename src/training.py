"""Fit the selected outfit retrieval module and calibrate its rejection rule."""
import numpy as np
from .features import normalized
from .member import fit_member
from .metric import fit_embedding
from .palette import build_palette_bank, fit_palette
from .recognition import accept_outfits, match, project_outfits, rank_outfits, whiten_outfits


def fit(data, identity, features, train, palettes=None, names=None):
    rows, x = data[train], features[train]
    model = fit_member(identity[train], rows, x)
    center, projection, whitening = fit_embedding(x, rows)
    model.update(outfit_center=center, projection=projection, outfit_whitening=whitening)
    model.update(build_wardrobe(rows, x, model))
    if palettes is not None:
        profile = palettes[train]
        model["outfit_palette_weights"] = fit_palette(profile, rows[:, 1])
        model.update(build_palette_bank(rows, profile, model["ref_labels"], model["outfit_palette_weights"], names))
    return model


def build_wardrobe(rows, features, model):
    embedded = project_outfits(features, model)
    whitened = whiten_outfits(features, model)
    labels, indices = np.unique(rows[:, 1], return_inverse=True)
    refs, global_refs, owners = [], [], []
    for i in range(len(labels)):
        take = indices == i
        refs.append(normalized(embedded[take].mean(0)))
        global_refs.append(normalized(whitened[take].mean(0)))
        owners.append(rows[take, 0][0])
    return dict(refs=np.stack(refs), whitened_refs=np.stack(global_refs),
                ref_labels=labels, ref_members=np.asarray(owners))


def known_queries(rows, features, model, palettes=None, *, omit_truth=False):
    predicted = np.full(len(rows), "", dtype="U40")
    score = np.full(len(rows), -2.)
    margin = np.zeros(len(rows))
    for member in np.unique(rows[:, 0]):
        take = rows[:, 0] == member
        color = palettes[take] if palettes is not None else None
        omitted = rows[take, 1] if omit_truth else None
        classes, values, evidence = rank_outfits(features[take], member, model, color, omitted=omitted)
        if len(classes):
            predicted[take], score[take], margin[take] = match(values, classes)
            if evidence is not None:
                score[take] = evidence
    return predicted, score, margin


def macro(mask, labels, values):
    included = np.unique(labels[mask])
    return float(np.mean([values[mask & (labels == label)].mean() for label in included])) if len(included) else 0.


def metrics(rows, observations, model):
    predicted, score, gap = observations
    labels = rows[:, 1]
    known = np.isin(labels, model["ref_labels"])
    accepted = accept_outfits(score, gap, model)
    correct = predicted == labels
    return dict(n=len(rows), registered=int(known.sum()), unregistered=int((~known).sum()),
                macro_top1=macro(known, labels, correct),
                macro_correct_reported=macro(known, labels, accepted & correct),
                macro_wrong_reported=macro(known, labels, accepted & ~correct),
                macro_unknown_false_accept=macro(~known, labels, accepted))


def calibrate_outfits(rows, features, model, target=.05, *, palettes=None):
    predicted, score, gap = known_queries(rows, features, model, palettes)
    labels = rows[:, 1]
    known = np.isin(labels, model["ref_labels"])
    _, indices, counts = np.unique(labels, return_inverse=True, return_counts=True)
    weights = 1 / counts[indices]
    registered = weights * known
    unknown = weights * ~known
    pseudo_weights = registered / max(registered.sum(), 1)
    _, pseudo_score, pseudo_gap = known_queries(rows, features, model, palettes, omit_truth=True)
    utility = registered * np.where(predicted == labels, 1, -2) / max(registered.sum(), 1)
    unknown /= max(unknown.sum(), 1)
    best = (0., 0., dict(threshold=12., margin=0., outfit_gap_weight=0.))
    for beta in (0., .25, .5, 1., 1.5, 2., 3., 5., 8.):
        combined = score + beta * gap
        pseudo_combined = pseudo_score + beta * pseudo_gap
        order = np.argsort(-combined, kind="stable")
        sorted_scores = combined[order]
        last_in_tie = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
        for minimum in (0., .01, .025, .05, .075, .10):
            gate = (gap >= minimum) & (predicted != "")
            false = np.cumsum((unknown * gate)[order])
            value = np.cumsum((utility * gate)[order])
            # A valid but withheld outfit gives a harder negative for the same member.
            pseudo_gate = (pseudo_gap >= minimum) & (pseudo_score > -2.)
            pseudo_order = np.argsort(pseudo_combined[pseudo_gate])
            pseudo_values = pseudo_combined[pseudo_gate][pseudo_order]
            cumulative = np.r_[0., np.cumsum(pseudo_weights[pseudo_gate][pseudo_order])]
            pseudo_false = cumulative[-1] - cumulative[np.searchsorted(pseudo_values, sorted_scores)]
            eligible = np.flatnonzero(last_in_tie & (false <= target + 1e-9) & (pseudo_false <= .09))
            if not len(eligible):
                continue
            index = eligible[value[eligible].argmax()]
            rank = (float(value[index]), -float(false[index]))
            if rank > best[:2]:
                best = (*rank, dict(threshold=float(sorted_scores[index]), margin=minimum,
                                    outfit_gap_weight=beta))
    model.update(best[2])
    return metrics(rows, (predicted, score, gap), model)

