"""Use the production detector and classifier. Suggestions always remain pending."""

from dataclasses import replace
from functools import lru_cache

from ..catalog import MEMBERS
from .dataset import View, default_roi, intersect


@lru_cache(maxsize=1)
def _pipeline():
    from ..pipeline import Pipeline

    return Pipeline()


@lru_cache(maxsize=1)
def _segmenter():
    from .sam import PromptSegmenter

    return PromptSegmenter()


def _needs_mask(view):
    return (view.cloth_mask is None and view.mask.getextrema() == (255, 255)
            and (view.method.endswith("矩形候选蒙版") or view.method in ("人物框", "待修正人框")))


def _needs_label(sheet):
    return not sheet.manual_label and not sheet.outfit_id


def _detect(image, pixels):
    regions = []
    for box, _ in _pipeline().detector.boxes(pixels):
        clipped = intersect((0, 0, *image.size), tuple(map(round, box)))
        if clipped:
            mask = image.crop(clipped).getchannel("A")
            regions.append(View(clipped, mask, default_roi(clipped), method="人物框"))
    return sorted(regions, key=lambda v: (v.box[0] + v.box[2], v.box[1] + v.box[3]))


def suggest_frame(store, sheets):
    """Commit the entire source atomically. Respect manual labels, masks and removed regions."""
    pending = [s for s in sheets if s.status == "pending"]
    detect = len(sheets) == len(pending) == 1 and not pending[0].views
    if detect and pending[0].manual_label:
        return False
    tasks = [(s, v) for s in pending for v in s.views if _needs_label(s) or _needs_mask(v)]
    if not detect and not tasks:
        return False

    import numpy as np
    from ..detector import rgb

    image = store.image(pending[0])
    pixels = np.asarray(rgb(image))
    if detect:
        tasks = [(pending[0], view) for view in _detect(image, pixels)]
        if not tasks:
            return False
        if len(tasks) > 1 and (pending[0].member or pending[0].outfit_id):
            raise ValueError("整图已指定成员或服装，请先手动框出对应人物。")
    boxes = [view.box for sheet, view in tasks if _needs_label(sheet)]
    predictions = iter(_pipeline().classify(pixels, boxes) if boxes else ())
    encoding = None
    by_sheet = {}
    for sheet, view in tasks:
        draft = replace(sheet, views=[view])
        if _needs_mask(view):
            segmenter = _segmenter()
            if encoding is None:
                encoding = segmenter.encode(image)
            mask = segmenter.mask(encoding, view.box).crop(view.box)
            if mask.getextrema() == (0, 255):
                draft.views = [replace(view, mask=mask, method="SAM 2.1")]
        if _needs_label(sheet):
            prediction = next(predictions)
            member, ident = prediction.get("member"), prediction.get("outfit_id")
            if ident and member in MEMBERS and (not sheet.member or sheet.member == member):
                if store.catalog.contains(member, ident):
                    draft.member, draft.outfit_id = member, ident
        by_sheet.setdefault(sheet.id, []).append(draft)

    if detect:
        store.split_people(pending[0], by_sheet[pending[0].id])
        return True
    changed = []
    for sheet in pending:
        drafts = by_sheet.get(sheet.id)
        if not drafts:
            continue
        # Existing multi-view sheets share one label. Ambiguous proposals require manual review.
        views = {d.views[0].seq: d.views[0] for d in drafts}
        draft = replace(sheet, views=[views.get(v.seq, v) for v in sheet.views])
        if len({(d.member, d.outfit_id) for d in drafts}) == 1:
            draft.member, draft.outfit_id = drafts[0].member, drafts[0].outfit_id
        if draft != sheet:
            changed.append(draft)
    if changed:
        store.save_many(changed, group=sheets)
    return bool(changed)
