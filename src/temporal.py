"""Hold a verified outfit through a brief confidence drop on the same track."""


class OutfitHistory:
    def __init__(self):
        self.confirmed = None
        self.confirmed_at = 0.

    def clear(self):
        self.confirmed = None
        self.confirmed_at = 0.

    def apply(self, label, ranked, timestamp):
        previous = self.confirmed
        if not label["member"] or (previous and previous["member"] != label["member"]):
            self.clear()
            previous = None

        if label["outfit_id"]:
            self.confirmed = label
            self.confirmed_at = timestamp
        elif previous and ranked == previous["outfit_id"] and timestamp - self.confirmed_at <= .75:
            return dict(label, outfit_id=previous["outfit_id"], outfit=previous["outfit"],
                        outfit_status="matched")
        elif self.confirmed is not None:
            self.clear()
        return label

