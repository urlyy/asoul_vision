"""Accumulate independent views on one track and bridge brief confidence drops."""

import numpy as np

EVIDENCE_HALF_LIFE = 0.75
UNKNOWN_VIEWS = 3
UNKNOWN_MIN_SPAN = 0.6
CONFLICT_VIEWS = 5
CONFLICT_MIN_SPAN = 2.0
UNKNOWN_WINDOW = 3.0
UNKNOWN_MAX_GAP = 1.5


def distinct_view(view, previous):
    """Ignore uniform changes in exposure and small, localized overlays."""
    delta = view - previous
    residual = np.abs(delta - np.median(delta, axis=(0, 1)))
    return np.minimum(residual, 0.20).mean() >= 0.025


class OutfitHistory:
    def __init__(self):
        self.clear()

    def clear(self):
        self.confirmed = None
        self.confirmed_at = 0.0
        self.challenger = None
        self.leads = {}
        self._clear_unknown()

    def _clear_unknown(self):
        self.pending_member = None
        self.pending_at = None
        self.last_view = None
        self.views = []
        self.unknown_confirmed = False

    def expired(self, now):
        return self.pending_at is not None and not 0 <= now - self.pending_at <= UNKNOWN_MAX_GAP

    def _unknown(self, label, observation, now):
        member = label["member"]
        conflict = label.pop("_catalog_conflict", False)
        if self.pending_member != member or self.expired(now):
            self.clear()
        if observation is not None and (self.pending_at is None or now > self.pending_at):
            _, view = observation
            self.views = [v for v in self.views if now - v[0] <= UNKNOWN_WINDOW]
            if all(distinct_view(view, old) for _, old, _ in self.views):
                self.pending_member, self.pending_at = member, now
                self.last_view = observation
                self.views.append((now, view, conflict))
                # A probable catalog match can be a colour variant, but a brief
                # lighting change should not be enough to announce one.
                clear = [t for t, _, competing in self.views if not competing]
                if (
                    (not conflict and len(clear) >= UNKNOWN_VIEWS and now - clear[0] >= UNKNOWN_MIN_SPAN)
                    or (len(self.views) >= CONFLICT_VIEWS and now - self.views[0][0] >= CONFLICT_MIN_SPAN)
                ):
                    self.unknown_confirmed = True
        if self.unknown_confirmed:
            return label
        return dict(label, member=None, outfit_status="rejected")

    def apply(self, label, ranked, now):
        """Fuse per-rival margins from verified views, never logits from different heads."""
        evidence = label.pop("_joint_evidence", None)
        view = label.pop("_unknown_view", None)
        if label.get("outfit_status") == "unknown" and label.get("member"):
            return self._unknown(label, view, now)
        self._clear_unknown()
        if evidence is None:
            # The reviewer explicitly withheld evidence for an ambiguous pair.
            self.clear()
            return label
        scores, second, threshold, gap_weight = evidence
        scale = max(abs(threshold), 1e-6)
        confidence = scores[ranked] + gap_weight * (scores[ranked] - second)
        excess = (confidence - threshold) / scale
        current = label["outfit_id"]
        age = now - self.confirmed_at
        if (
            not 0 <= age < 4 * EVIDENCE_HALF_LIFE
            or (self.confirmed and label["member"] and label["member"] != self.confirmed["member"])
        ):
            self.clear()
        decay = 0.5 ** (age / EVIDENCE_HALF_LIFE) if self.confirmed else 0.0
        if self.confirmed and current != self.confirmed["outfit_id"]:
            old = self.confirmed["outfit_id"]
            # A rejected frame can keep its own top choice, never a different one.
            # A new accepted choice wins immediately if clear, or on its second vote.
            if old in scores and (ranked == old or current == ranked):
                rival = ranked if old != ranked else max((k for k in scores if k != old), key=scores.get)
                prior = self.leads.get(rival, 0.0)
                if ranked == old:
                    # Sustained agreement can bridge a dark or blurred frame,
                    # but only if this view still separates the two candidates.
                    support = min(decay * prior, (scores[old] - second) * (1.0 + gap_weight) / scale)
                else:
                    support = decay * min(0.5, prior)
                deficit = (scores[ranked] - scores[old]) * (1.0 + gap_weight) / scale
                if (
                    support > 0
                    and deficit + abs(excess) <= support
                    and (not current or current != self.challenger)
                ):
                    self.challenger = current
                    return dict(
                        label,
                        member=self.confirmed["member"],
                        outfit_id=old,
                        outfit=self.confirmed["outfit"],
                        outfit_status="matched",
                        outfit_score=scores[old],
                    )
            if not current:
                self.challenger = None
                return label
            self.clear()
        if not current:
            return label

        # Each view contributes a bounded lead over every other class. Confidence
        # just above its own model's cutoff carries little weight in later holds.
        quality = max(0.0, excess)
        self.leads = {
            k: min(
                1.0,
                decay * self.leads.get(k, 0.0)
                + min(quality, (scores[current] - value) * (1.0 + gap_weight) / scale),
            )
            for k, value in scores.items()
            if k != current
        }
        self.confirmed = label
        self.confirmed_at = now
        self.challenger = None
        return label
