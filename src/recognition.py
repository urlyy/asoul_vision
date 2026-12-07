"""Combine open-set member verification and outfit retrieval."""
import numpy as np
from .features import normalized
from .member import recognize_members
from .palette import aligned_similarity, rank_by_family, transform_palette


def match(scores, classes):
    best_index = scores.argmax(axis=1)
    best = scores[np.arange(len(scores)), best_index]
    second = np.partition(scores, -2, axis=1)[:, -2] if len(classes) > 1 else np.full(len(best), -1.)
    return classes[best_index], best, best - second


def project_outfits(features, model):
    return normalized((features - model.get("outfit_center", 0.)) @ model["projection"])


def whiten_outfits(features, model):
    return normalized(features @ model["outfit_whitening"])


def outfit_scores(vectors, member, model):
    keep = np.ones(len(model["ref_members"]), dtype=bool) if member is None else model["ref_members"] == member
    refs, labels = model["refs"][keep], model["ref_labels"][keep]
    classes = np.unique(labels)
    if not len(classes):
        return classes, np.empty((len(vectors), 0))
    similarity = project_outfits(vectors, model) @ refs.T
    if "outfit_whitening" in model:
        global_similarity = whiten_outfits(vectors, model) @ model["whitened_refs"][keep].T
        similarity = .2 * similarity + .8 * global_similarity
    return classes, np.column_stack([similarity[:, labels == outfit].max(axis=1) for outfit in classes])


def rank_outfits(vectors, member, model, palettes=None, *, omitted=None):
    classes, base = outfit_scores(vectors, member, model)
    removed = classes[None, :] == omitted[:, None] if omitted is not None else False
    base = np.where(removed, -2., base)
    if palettes is None or "outfit_palette_weights" not in model or not len(classes):
        return classes, base, None
    index = np.flatnonzero(model["ref_members"] == member)
    own_labels = model["ref_labels"][index]
    aligned = [index[np.flatnonzero(own_labels == label)[0]] for label in classes]
    query = transform_palette(palettes, model["outfit_palette_weights"])
    color = aligned_similarity(query, model["outfit_palette_refs"][aligned])
    ranked = rank_by_family(base, np.where(removed, -2., color), model["outfit_families"][aligned])
    return classes, ranked, base.max(axis=1)


def accept_outfits(score, gap, model):
    confidence = score + float(model.get("outfit_gap_weight", 0.)) * gap
    return (confidence >= float(model["threshold"])) & (gap >= float(model["margin"]))


def recognize_outfits(features, members, member_scores, model, palettes=None, *, include_rank=False):
    people = [dict(member=str(name), outfit_id=None, member_score=float(score), outfit_status="unknown")
              for name, score in zip(members, member_scores)]
    for name in np.unique(members):
        indices = np.flatnonzero(members == name)
        color = palettes[indices] if palettes is not None else None
        classes, values, evidence = rank_outfits(features[indices], name, model, color)
        if not len(classes):
            continue
        labels, scores, gap = match(values, classes)
        confidence = scores if evidence is None else evidence
        accepted = accept_outfits(confidence, gap, model)
        for index, label, score, keep in zip(indices, labels, confidence, accepted):
            people[index]["outfit_score"] = float(score)
            if include_rank:
                people[index]["_ranked_outfit"] = str(label)
            if keep:
                people[index].update(outfit_id=str(label), outfit_status="matched")
    return people


def predict_features(identity, garments, model, palettes=None):
    members, scores, accepted = recognize_members(identity, model, garments)
    result = [dict(member=None, outfit_id=None) for _ in identity]
    colors = palettes[accepted] if palettes is not None else None
    known = recognize_outfits(garments[accepted], members[accepted], scores[accepted], model, colors)
    for index, person in zip(np.flatnonzero(accepted), known):
        result[index] = person
    return result


def independent_outfits(features, model):
    classes, values = outfit_scores(features, None, model)
    labels, scores, gaps = match(values, classes)
    accepted = scores + float(model.get("independent_gap_weight", 1.0)) * gaps >= float(model["independent_threshold"])
    return labels, accepted
