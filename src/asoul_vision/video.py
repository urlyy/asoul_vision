"""Read a video file or user-supplied stream into the same tracker as screen capture."""

from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

import cv2

from .live import Live
from .pipeline import Pipeline

STREAM_SCHEMES = frozenset(("http", "https", "rtsp", "rtmp"))


def stream_predictions(source, *, start=0.0, duration=None, temporal=True):
    source = str(source)
    url = urlsplit(source)
    remote = bool(url.netloc and url.scheme in STREAM_SCHEMES)
    if remote:
        if start:
            raise ValueError("Start time is supported for video files only")
        capture = cv2.VideoCapture(
            source,
            cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000],
        )
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {source}")
        capture = cv2.VideoCapture(str(path))

    live = None
    try:
        if not capture.isOpened():
            raise OSError("Could not open the video input")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not 0 < fps < 1000:
            fps = 30.0
        if start:
            capture.set(cv2.CAP_PROP_POS_MSEC, 1000 * start)
        live = Live(Pipeline(), asynchronous=remote, temporal=temporal)
        first = None
        index = 0
        last_timestamp = None
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            if remote:
                timestamp = monotonic()
            else:
                position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if 0 < position < start:
                    # Some containers seek to the preceding keyframe.
                    continue
                nominal = start + index / fps
                timestamp = position if position > 0 else nominal
                if last_timestamp is not None and timestamp <= last_timestamp:
                    timestamp = last_timestamp + 1 / fps
            if first is None:
                first = timestamp
            if duration is not None and timestamp - first >= duration:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            people = live.update(rgb, timestamp=timestamp)
            yield dict(
                frame=index,
                timestamp=round(timestamp - first if remote else timestamp, 3),
                width=rgb.shape[1],
                height=rgb.shape[0],
                people=people,
            )
            index += 1
            last_timestamp = timestamp
        if not index:
            raise OSError("The video input returned no decodable frames")
    finally:
        capture.release()
        if live is not None:
            live.close()
