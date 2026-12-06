"""Compare local outfit colors while keeping structural variants separate."""
import re
import cv2
import numpy as np
from .features import normalized
from .metric import whiten

STRIPS = ((4, 8), (6, 10), (8, 12), (10, 14), (12, 16))
COLOR_SUFFIX = re.compile(
    r"(?<!^)(?:深|浅|亮|灰|淡|暗|漸變|渐变)?"
    r"(?:玫红|玫瑰红|藏青|宝蓝|天蓝|蓝绿|靛蓝|黑白|桃红|米黄|藕粉|金属|炫彩|红|橙|黄|绿|青|蓝|紫|白|黑|粉|灰|棕|米|金|银)(?:色)?(?=-|$)"
)


def outfit_family(name):
    return re.sub(r"-+", "-", COLOR_SUFFIX.sub("", name)).strip("-") or name


def describe_palette(crop):
    resized = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    strips = []
    for top, bottom in STRIPS:
        hue, saturation, value = hsv[top * 4:bottom * 4, 14:50].transpose(2, 0, 1).reshape(3, -1)
        chromatic = saturation >= 42
        gray = np.bincount((value[~chromatic].astype("i4") * 6) // 256, minlength=6)
        h = (hue[chromatic].astype("i4") * 15) // 180
        v = (value[chromatic].astype("i4") * 3) // 256
        hist = np.bincount(h * 3 + v, minlength=45).reshape(15, 3)
        hist = .7 * hist + .15 * np.roll(hist, 1, axis=0) + .15 * np.roll(hist, -1, axis=0)
        counts = np.r_[gray, hist.ravel()].astype("f4")
        strips.append(np.sqrt(counts / max(1., counts.sum())))
    return np.stack(strips)


def transform_palette(features, weights):
    return normalized(np.einsum("nfd,fde->nfe", features, weights))


def fit_palette(features, labels):
    return np.stack([whiten(features[:, i], labels, power=.7) for i in range(len(STRIPS))])


def build_palette_bank(rows, features, labels, weights, names):
    transformed = transform_palette(features, weights)
    refs = []
    for label in labels:
        take = rows[:, 1] == label
        scenes = rows[take, 3]
        evidence = transformed[take]
        scene_means = [normalized(evidence[scenes == scene].mean(0)) for scene in np.unique(scenes)]
        refs.append(normalized(np.mean(scene_means, axis=0)))
    return dict(outfit_palette_refs=np.stack(refs),
                outfit_families=np.asarray([outfit_family(names[label]) for label in labels]))


def aligned_similarity(query, refs):
    return np.mean([
        np.maximum.reduce([
            query[:, i] @ refs[:, j].T - .035 * abs(j - i)
            for j in range(max(0, i - 1), min(len(STRIPS), i + 2))
        ]) for i in range(len(STRIPS))
    ], axis=0)


def rank_by_family(global_scores, color_scores, families):
    weighted = .8 * global_scores + .2 * color_scores
    for family in np.unique(families):
        take = families == family
        if take.sum() < 2:
            continue
        visual = .55 * global_scores[:, take] + .45 * color_scores[:, take]
        weighted[:, take] = weighted[:, take].max(axis=1, keepdims=True) + visual - visual.max(axis=1, keepdims=True)
    return np.where(global_scores > -2., weighted, -2.)

