"""Three-way decisions from the shared outfit encoder and its foreground mask."""

import base64
import json

import cv2
import numpy as np

from .catalog import MEMBERS


def can_show_unknown(box):
    x, y, right, bottom = box
    return right - x >= 80 and bottom - y >= 160


def palette(rgb, foreground):
    """Compare clothing colours only inside the predicted torso foreground."""
    pixels = cv2.resize(rgb, (72, 72), interpolation=cv2.INTER_AREA)[18:60, 12:60]
    h, s, v = cv2.split(cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV))
    hue = np.where((s < 47) | (v < 48), 12, ((h + 7) // 15) % 12)
    bins = 4 * hue + np.digitize(v, [62, 140, 210])
    mask = cv2.resize(foreground.reshape(12, 12)[3:10, 2:10], (48, 42))
    # A second histogram retains pale tints that look neutral in the main one.
    tint = np.where((s < 10) | (v < 42), 12, ((h + 7) // 15) % 12)
    histogram = np.concatenate([
        np.bincount(bins.ravel(), weights=mask.ravel(), minlength=52),
        np.bincount(tint.ravel(), weights=mask.ravel(), minlength=13),
    ])
    return np.sqrt(histogram / max(1e-6, mask.sum())).astype(np.float32)


def profile_score(logits, winner, profile, tint):
    """Compare the whole pattern of rival scores to a known style, including near ties."""
    center, scale, prototypes, mean, spread = profile
    row = (logits - center) / scale
    similarity = (row @ prototypes[winner]) / max(1e-6, np.linalg.norm(row))
    return (similarity - mean[winner]) / spread[winner] + 14 * (tint - 1)


def saturated_hues(pixels, foreground):
    """Foreground hue mass at two saturation levels, smoothed across the red seam."""
    h, s, v = cv2.split(cv2.cvtColor(pixels[48:160, 32:160], cv2.COLOR_RGB2HSV))
    mask = cv2.resize(foreground.reshape(12, 12)[3:10, 2:10], (128, 112))
    weight = mask * np.clip((v.astype("f") - 35) / 40, 0, 1)
    bins = (h // 5).ravel()
    hist = []
    for threshold in (50, 95):
        weights = np.clip((s.astype("f") - threshold) / 45, 0, 1) * weight
        hist.append(np.bincount(bins, weights=weights.ravel(), minlength=36))
    mass = np.asarray(hist) / max(0.0001, mask.sum())
    return (np.roll(mass, -1, axis=1) + np.roll(mass, 1, axis=1) + 2 * mass) / 4


class OpenSet:
    """Use the shared encoder for the full crop and optional identity checks."""

    def __init__(self, metadata, pairs):
        config = json.loads(metadata["open_set"])
        self.members = config["members"]
        self.joint_members = json.loads(metadata.get("joint_members", "[]"))
        if self.joint_members and sorted(self.joint_members) != sorted(MEMBERS):
            raise ValueError("联合识别头的成员顺序无效")
        self.low = float(config["low"])
        self.borderline = float(config["borderline"])
        self.colour_min = float(config["colour_min"])
        self.profile_min = float(config["profile_min"])
        self.profile = [np.asarray(v, dtype="f") for v in config["profile"]]
        if sorted(self.members) != sorted(MEMBERS) or not 0 < self.low < self.borderline:
            raise ValueError("成员或衣款判别参数无效")
        data = base64.b64decode(metadata["palettes"], validate=True)
        gallery = np.frombuffer(data, np.uint8).reshape(-1, 65).astype(np.float32)
        for part in (gallery[:, :52], gallery[:, 52:]):
            part /= np.maximum(np.linalg.norm(part, axis=1, keepdims=True), 1)
        sizes = config["counts"]
        if len(sizes) != len(pairs) or min(sizes) < 1 or sum(sizes) != len(gallery):
            raise ValueError("衣款颜色参照与模型不一致")
        self.gallery = np.split(gallery, np.cumsum(sizes[:-1]))
        self.style_reference = None
        if "style_reference" in config:
            styles = np.asarray(config["style_reference"], dtype="f")
            if (not self.joint_members or styles.shape != (len(pairs), 74)
                    or not np.isfinite(styles).all() or np.any(styles[:, 1] <= 0)
                    or np.any((styles[:, 2:] < 0) | (styles[:, 2:] > 1))):
                raise ValueError("衣款分数与色相参照无效")
            self.style_reference = styles
        self.dual_style = metadata.get("dual_style")
        if self.dual_style is not None and (self.dual_style != "v1" or self.style_reference is None):
            raise ValueError("衣款结构和配色分支缺少对应的校准参数")
        self.portrait_check = metadata.get("portrait_check")
        if self.portrait_check is not None and (self.portrait_check != "v1" or not self.dual_style):
            raise ValueError("局部成员复核参数无效")

    @property
    def evidence_width(self):
        if self.portrait_check:
            return 177
        if self.dual_style:
            return 162
        return 159 if self.joint_members else 152

    def decide(self, head, pixels, box, winner, logits, member, *, final_score=None, review=None):
        """Return a status override and member, or None to use the catalog verdict."""
        if head.shape != (self.evidence_width,) or not np.isfinite(head).all() or not np.isfinite(logits).all():
            raise ValueError("成员与衣款可见度输出无效")
        primary = logits.max()
        scores = head[:5]
        first = int(scores.argmax())
        identity = self.members[first]
        confidence = scores[first]
        margin = confidence - np.partition(scores, -2)[-2]
        stranger, visibility, similarity = head[5:8]
        rejected = ("rejected", None)
        if stranger >= 0.40 or confidence < 0.30:
            return rejected
        if self.joint_members:
            final = logits[winner] if final_score is None else final_score
            result = self._joint_decision(
                head, pixels, box, winner, logits, member, final, identity, confidence, margin
            )
            if self.portrait_check and review is not None and result != ("unknown", identity):
                if self._confirm_member(
                    head, pixels, box, first, identity != member, confidence, margin,
                    result == rejected and primary < self.low and final < self.borderline, review,
                ):
                    return "unknown", identity
            return result
        if visibility < 0.20:
            return rejected
        conflict = identity != member and (margin > 0.30 or scores[self.members.index(member)] < 0.30)
        if conflict and primary >= self.borderline:
            return rejected
        # A colour variant can have strong catalog logits. Check the learned
        # foreground independently of how far the winning class leads.
        reference = self.gallery[winner]
        colours = palette(pixels, head[8:])
        colour = (reference[:, :52] @ colours[:52]).max()
        tint = (reference[:, 52:] @ colours[52:]).max()
        # A reviewer correcting the primary class should not be penalised for
        # a score pattern calibrated only on correct primary classifications.
        same = winner == logits.argmax()
        unusual = same and profile_score(logits, winner, self.profile, tint) < self.profile_min
        # A close-up may show a distinctive collar but too little clothing to
        # claim novelty. Keep the ordinary catalog threshold in force.
        supported = (
            final_score is not None and final_score >= self.low and same and identity == member
            and confidence >= 0.50 and colour >= self.colour_min
        )
        if visibility < 0.55 and supported:
            return None
        if visibility < 0.40:
            return rejected
        if supported and final_score >= self.borderline and not unusual and similarity >= 0.30:
            return None
        novel = (
            primary < self.low
            or (primary < self.borderline and similarity < 0.40 and colour < 0.935)
            or colour < self.colour_min
            or unusual
        )
        if not novel:
            return rejected if conflict else None
        if (
            confidence < 0.50 or margin < 0.23 or stranger >= 0.16 or visibility < 0.55
            or not can_show_unknown(box) or (identity != member and confidence < 0.70)
        ):
            return rejected
        return "unknown", identity

    @staticmethod
    def upper_view(pixels):
        return cv2.resize(pixels[:125, 12:180], (192, 192))

    def check_catalog(self, head, identity, member, *, local=False):
        """Allow independent catalog evidence only for the same clearly visible member."""
        primary = int(head[:5].argmax())
        return (
            self.members[primary] == identity == member == self.joint_members[int(head[152:157].argmax())]
            and head[primary] >= 0.50 and head[primary] - np.partition(head[:5], -2)[-2] >= 0.23
            and head[5] < (0.16 if local else 0.25) and head[6] >= 0.55 and head[157] >= 3
            and head[158] < 0 and head[159] < 0
        )

    def _confirm_member(self, head, pixels, box, first, conflict, confidence, margin, weak, review):
        """Only revisit a weak rejection or a conflict between member and catalog."""
        if not (weak or conflict) or not can_show_unknown(box) or head[157] < 3 or head[6] < 0.55:
            return False
        agrees = self.joint_members[int(head[152:157].argmax())] == self.members[first]
        if conflict:
            if head[5] >= 0.16 or margin < 0.20:
                return False
        elif not agrees:
            return False
        # A borderline non-target score requires an unambiguous original member
        # and an independently readable view that passes the regular veto.
        if head[5] >= 0.16 and (
            head[5] >= 0.25 or head[6] < 0.65 or confidence < 0.50 or margin < 0.23
        ):
            return False
        if head[162:167].argmax() != first:
            return False
        views = np.stack([
            self.upper_view(pixels),
            cv2.resize(pixels[:72, 24:168], (192, 192)),
            pixels[:, ::-1],
        ])
        evidence = review(views)
        if evidence.shape != (3, self.evidence_width) or not np.isfinite(evidence).all():
            raise ValueError("局部成员复核输出无效")
        upper, face, mirrored = evidence
        votes = np.stack([head[162:167], upper[167:172], face[172:177]])
        if not np.all(votes.argmax(1) == first):
            return False
        mean = votes.mean(0)
        separation = mean[first] - np.partition(mean, -2)[-2]
        if mean[first] < 0.45 or separation < (0.20 if conflict else 0.10):
            return False

        def confirms(row):
            scores = row[:5]
            return (
                scores[first] >= 0.50 and scores[first] - np.partition(scores, -2)[-2] >= 0.23
                and scores.argmax() == first and row[5] < 0.16 and row[6] >= 0.55 and row[157] >= 3
                and (not agrees or self.joint_members[int(row[152:157].argmax())] == self.members[first])
            )

        if not agrees:
            return confirms(upper) and confirms(mirrored)
        return confirms(upper) or confirms(mirrored)

    def _joint_decision(self, head, pixels, box, winner, logits, member, final, identity, confidence, margin):
        """Use joint colour and framing evidence without equating a tight crop with blur."""
        rejected = ("rejected", None)
        stranger, visibility = head[5:7]
        second_identity = self.joint_members[int(head[152:157].argmax())]
        readable, recoloured = head[157:159]
        same = winner == logits.argmax()
        agreement = identity == second_identity
        partial = readable < 3 or not can_show_unknown(box)
        if partial or visibility < 0.40:
            gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
            edges = cv2.Laplacian(gray, cv2.CV_16S)
            if np.mean(np.abs(edges) > 10) < 0.01:
                return rejected
        colors = palette(pixels, head[8:152])
        reference = self.gallery[winner]
        tint = (reference[:, 52:] @ colors[52:]).max()
        pattern = profile_score(logits, winner, self.profile, tint)
        if partial:
            # A sharp close-up can identify a known style, but cannot prove novelty.
            if (not agreement or identity != member) and final < self.borderline:
                return rejected
            if pattern < -5 and (not same or final < self.low):
                return rejected
            return rejected if identity != member and margin > 0.30 else None
        if visibility < 0.35 or (margin < 0.23 and pattern < self.profile_min):
            return rejected
        colour = (reference[:, :52] @ colors[:52]).max()
        changed = recoloured > 2 and colour < 0.94
        weak = logits.max() < self.low and final < self.borderline
        unusual = same and pattern < self.profile_min and final < 1.3 * self.borderline
        eligible = (
            confidence >= 0.50 and margin >= 0.23 and stranger < 0.16 and visibility >= 0.55
            and (agreement or identity == member or confidence >= 0.70)
        )
        if self.style_reference is not None and eligible:
            style = self.style_reference[winner]
            if same:
                # The full score pattern must also be unusual without the tint penalty.
                centered = logits - logits.mean()
                relative = centered[winner] / max(1e-6, np.linalg.norm(centered))
                rare = relative < style[0] - 3 * style[1] and final <= logits[winner]
                unusual = pattern - 14 * (tint - 1) < -2 and (unusual or rare)
            if not changed and recoloured > 0:
                # A global cast usually adds more faint hues than saturated ones.
                hues = saturated_hues(pixels, head[8:152])
                total, vivid = np.maximum(hues - style[2:].reshape(2, 36), 0).sum(axis=1)
                changed = (recoloured > 3 and colour < 0.96) or vivid > max(0.075, 0.55 * total)
            if self.dual_style:
                variant, structure, prototype = head[159:162]
                changed = (changed and variant > 0) or (variant > 6 and colour < 0.96) or variant > 8
                # Both structural distances refer to the primary model's winning family.
                if same:
                    supported = (
                        structure > -1.5 and prototype > -2.5 and variant < 0 and recoloured < 0
                        and final >= self.borderline and final > logits[winner]
                    )
                    mismatch = (
                        structure < -2 and colour < 0.90 and final < 1.3 * self.borderline
                        and (prototype < -1.5 or colour < 0.85)
                    )
                    unusual = mismatch or (unusual and not supported)
        if not (changed or weak or unusual):
            if identity != member and (margin > 0.30 or second_identity != member):
                return rejected
            return None
        if not eligible:
            return rejected
        return "unknown", identity
