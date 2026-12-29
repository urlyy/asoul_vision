"""Replay local clips through Live, scoring only the manually labelled frames.

Run `asoul evaluate --clips clips.json --stride 2 --output report.json`.
The manifest is a JSON list. Each item has a video path relative to the working
directory and one or more zero-based frame numbers with complete annotations.
Boxes must be in the video's own pixel coordinates.

[{"path": "clip.mp4", "anchors": [{"frame": 120, "people": [
    {"member": "bella", "outfit_id": "zv-0018", "box": [80, 20, 190, 315]}
]}]}]
"""

from collections import Counter
from concurrent.futures import Future
from pathlib import Path

import cv2

from asoul_vision.live import Live

from .person.evaluate import match


class NextFrame:
    """Deterministic one-frame delivery lag, independent of inference hardware."""

    def submit(self, function, *args):
        result = Future()
        result.set_result(function(*args))
        return result

    def shutdown(self, **kwargs):
        pass


def score(people, shown):
    matches = match([p["box"] for p in shown], [p["box"] for p in people])
    counts = Counter(
        anchors=1, people=len(people), missing=len(people) - len(matches), unmatched=len(shown) - len(matches)
    )
    for i, j in matches.items():
        if people[j]["member"] != shown[i]["member"]:
            counts["wrong_member"] += 1
        elif not shown[i].get("outfit_id"):
            counts["unknown_outfit"] += 1
        elif people[j]["outfit_id"] != shown[i]["outfit_id"]:
            counts["wrong_outfit"] += 1
        else:
            counts["correct"] += 1
    return counts


def replay(pipeline, row, *, stride=1, lag=False, temporal=True):
    if lag and not temporal:
        raise ValueError("Frame-only prediction is synchronous and cannot simulate a delayed result")
    anchors = {a["frame"]: a["people"] for a in row["anchors"]}
    if not anchors or min(anchors) < 0 or len(anchors) != len(row["anchors"]) or stride < 1:
        raise ValueError("Use unique non-negative anchor frames and positive stride")
    path = Path(row["path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    capture = cv2.VideoCapture(str(path))
    live = Live(pipeline, asynchronous=False, temporal=temporal)
    if lag:
        live.pool = NextFrame()
    counts = Counter()
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not 0 < fps < 1000:
            raise ValueError(f"Cannot read frame rate for {path}")
        frame = 0
        while capture.grab():
            if frame % stride == 0 or frame in anchors:
                ok, image = capture.retrieve()
                if not ok:
                    raise OSError(f"Cannot decode {path} at frame {frame}")
                now = frame / fps
                shown = live.update(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), timestamp=now)
                counts.update(
                    frames=1,
                    displayed=len(shown),
                    weak_displayed=sum(live.tracks.recent[p["track_id"]].seen_at != now for p in shown),
                )
                if frame in anchors:
                    counts.update(score(anchors[frame], shown))
            frame += 1
        if counts["anchors"] != len(anchors):
            raise ValueError(f"{path} ended before all labelled frames were decoded")
    finally:
        live.close()
        capture.release()
    return counts
