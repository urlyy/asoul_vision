"""Hold a verified outfit through a brief confidence drop on the same track."""


EVIDENCE_HALF_LIFE = 0.75


class OutfitHistory:
    def __init__(self):
        self.clear()

    def clear(self):
        self.confirmed = None
        self.confirmed_at = 0.0
        self.challenger = None
        self.leads = {}

    def apply(self, label, ranked, now):
        """Fuse per-rival margins from verified views, never logits from different heads."""
        evidence = label.pop("_joint_evidence", None)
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
