import base64
import os
import json
import shutil
import subprocess as sp
import multiprocessing as mp
import queue
import signal
import traceback
from concurrent.futures import (
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
    FIRST_COMPLETED,
)
from pathlib import Path
from PIL import Image
import numpy as np
from cli import PLAN, HERE, jobs, result, write, read

out = Path("results")


def parts_for(bv, request):
    path = Path("parts") / (bv + ".json")
    if not path.exists():
        parts = request("parts", bv)
        write(path, json.dumps(parts, ensure_ascii=False).encode())
    parts = read(path)
    if not parts or any(
        type(p["cid"]) is not int
        or p["cid"] <= 0
        or type(p["page"]) is not int
        or p["page"] < 1
        or p["duration"] <= 0
        for p in parts
    ):
        raise ValueError("无效分P " + bv)
    content = [
        p for p in parts
        if p["duration"] > 30 or not (
            "防撞" in p["title"] or p["title"].strip() in {"❤", "❤v❤", "❤️", "♥"}
        )
    ]
    if not content:
        raise ValueError("只有防撞或片尾，需核对 " + bv)
    clean = [p for p in content if "弹幕" not in p["title"] or "无弹幕" in p["title"]]
    # An unlabelled bumper (sometimes just a heart) is not a clean recording.
    if any(p["duration"] > 900 for p in content) and all(p["duration"] <= 30 for p in clean):
        return [p for p in content if p["duration"] > 30]
    return clean or content


def signature(image, box):
    """A compact colour and layout descriptor stored only in the local checkpoint."""
    import cv2

    x, y, r, b = box
    crop = cv2.resize(image[y:b, x:r], (48, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop[16:56, 10:38], cv2.COLOR_RGB2HSV)
    parts = []
    for band in np.split(hsv, 2):
        h, s, v = cv2.split(band)
        hue = np.where((s < 45) | (v < 50), 12, ((h + 7) // 15) % 12)
        bins = hue * 3 + np.digitize(v, [85, 180])
        parts.extend(np.bincount(bins.ravel(), minlength=39).tolist())
    return parts


def descriptor(person):
    def unit(x):
        return x / max(np.linalg.norm(x), 1.e-6)

    colour = unit(np.sqrt(np.asarray(person["signature"], np.float32)))
    visual = np.frombuffer(base64.b64decode(person["appearance"], validate=True), np.int8)
    return unit(np.concatenate([unit(visual.astype(np.float32)), 1.2 * colour]))


def cluster(items):
    """Average linkage with a cannot-link constraint for simultaneous outfits."""
    vectors = np.stack([descriptor(item[3]) for item in items])
    times = np.array([item[0] for item in items])
    clusters = []
    # Limit the pairwise matrix even when an entire recording is a new outfit.
    for start in range(0, len(items), 384):
        clusters.extend([[i] for i in range(start, min(start + 384, len(items)))])
        active = clusters[-768:]
        means = np.stack([vectors[group].mean(0) for group in active])
        similarity = means @ means.T
        seen = {}
        for i, group in enumerate(active):
            for t in times[group]:
                peers = seen.setdefault(t, [])
                peers.append(i)
                similarity[i, peers] = similarity[peers, i] = -np.inf
        while True:
            i, j = np.unravel_index(similarity.argmax(), similarity.shape)
            if similarity[i, j] < 0.50:
                break
            a, b = len(active[i]), len(active[j])
            merged = (similarity[i] * a + similarity[j] * b) / (a + b)
            similarity[i] = similarity[:, i] = merged
            similarity[j] = similarity[:, j] = -np.inf
            active[i].extend(active[j])
            active[j].clear()
        clusters = [group for group in clusters if group]
    for group in clusters:
        yield [items[i] for i in sorted(group)]


def confirmed_views(group, interval):
    """Require three distinct views in five sampling positions on one part."""
    from itertools import combinations

    from asoul_vision.temporal import distinct_view

    vectors = [descriptor(item[3]) for item in group]
    views = []
    for *_, person in group:
        data = person.get("view")
        if data:
            pixels = np.frombuffer(base64.b64decode(data, validate=True), dtype=np.uint8)
            views.append(pixels.reshape(10, 6, 3).astype("f") / 255)
        else:
            views.append(None)

    def independent(i, j):
        if not 0.50 <= vectors[i] @ vectors[j] < 0.995:
            return False
        if views[i] is None or views[j] is None:
            # An old checkpoint lacks raw view fingerprints. Require the
            # appearance itself to change, not just a histogram bin.
            a, b = vectors[i][:768], vectors[j][:768]
            return a @ b < 0.995 * np.linalg.norm(a) * np.linalg.norm(b)
        return distinct_view(views[i], views[j])

    confirmed = set()
    for i, (_, page, second, _) in enumerate(group):
        window = []
        for j in range(i + 1, len(group)):
            _, part, when, _ = group[j]
            if part != page or when - second > 4 * interval:
                break
            if when > second:
                window.append(j)
        for j, k in combinations(window, 2):
            if group[j][2] < group[k][2] and independent(i, j) and independent(i, k) and independent(j, k):
                confirmed.update((i, j, k))
    return [group[i] for i in sorted(confirmed)]


def grouped_hits(hits, interval=5):
    grouped = {}
    for key, items in hits.items():
        if key.startswith("unknown-"):
            for i, group in enumerate(cluster(items)):
                verified = confirmed_views(group, interval)
                if verified:
                    grouped[f"{key}-{i}"] = verified
        else:
            grouped[key] = items
    return grouped


def remember(hits, row):
    seen = set()
    for person in row["people"]:
        key = person["outfit_id"]
        if not key:
            if not person["member"] or person["outfit_status"] != "unknown":
                continue
            key = "unknown-" + person["member"]
        elif key in seen:
            continue
        seen.add(key)
        hits.setdefault(key, []).append(
            (row["second"], row["page"], row["part_second"], person)
        )


def gallery(bv, hits, cache):
    cards = []
    folder = Path("images") / bv
    folder.mkdir(parents=True, exist_ok=True)
    for oid, items in hits.items():
        person = items[0][3]
        frames = []
        representative = (len(items) - 1) // 2
        if not person["outfit_id"] and len(items) > 2:
            vectors = np.stack([descriptor(p) for _, _, _, p in items])
            representative = 1 + int((vectors[1:-1] @ vectors.mean(0)).argmax())
        for i in sorted({0, representative, len(items) - 1}):
            t, page, sec, target = items[i]
            dest = folder / f"{t}.jpg"
            if not dest.exists():
                tmp = dest.with_suffix(".tmp")
                shutil.copyfile(cache / dest.name, tmp)
                tmp.replace(dest)
            frames.append(
                dict(
                    label="唯一"
                    if len(items) == 1
                    else "首次"
                    if i == 0
                    else "末次"
                    if i == len(items) - 1
                    else "代表",
                    box=target["box"],
                    second=t,
                    page=page,
                    part_second=sec,
                    image=dest.as_posix(),
                )
            )
        cards.append(
            dict(
                id=oid,
                unknown=not person["outfit_id"],
                name=person["outfit"],
                member=person["member"],
                hits=len(items),
                frames=frames,
            )
        )
    return cards


def sample_ticks(start, end, interval, duration):
    begin, limit = (600, duration - 300) if duration > 900 else (0, duration)
    first = max(begin, start + (-start % interval))
    return range(first, min(end, limit), interval)


def part_ticks(bv, part, start, duration, interval):
    ticks = sample_ticks(start, start + part["duration"], interval, duration)
    if not ticks or ticks[-1] - start != part["duration"] - 1:
        return ticks
    # The integer duration may include a final fraction of audio beyond the video.
    video = Path(f"{bv}-{part['cid']}.m4s")
    marker = out / f"{bv}-{part['cid']}.duration"
    if video.exists() and not marker.exists():
        value = sp.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=duration", "-of", "csv=p=0", str(video),
        ]).strip()
        if value and value != b"N/A":
            write(marker, value)
    if marker.exists():
        actual = float(marker.read_bytes())
        last = ticks[-1] - start
        if last < actual <= last + 0.5 and video.exists():
            checkpoint = out / f"{bv}-P{part['page']}.jsonl"
            if checkpoint.exists() and checkpoint.read_bytes().count(b"\n") >= len(ticks):
                return ticks
            # The last frame can start before the tick and extend past it.
            pts = sp.check_output([
                "ffprobe", "-v", "error", "-read_intervals", f"{max(0, last - 2)}%",
                "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                "-of", "csv=p=0", str(video),
            ]).splitlines()
            end = max((float(v) for v in pts if v and v != b"N/A"), default=actual)
            if last - 0.5 <= end < last:
                write(marker, str(end).encode())
                actual = end
        if last - 0.5 <= actual <= last:
            return ticks[:-1]
    return ticks


def process(job, parts, log):
    interval = job["interval_seconds"]
    bv = job["bvid"]
    duration = sum(p["duration"] for p in parts)
    start = 0
    hits = {}
    cache = Path("cache") / bv
    cache.mkdir(parents=True, exist_ok=True)
    count = 0
    for p in parts:
        page = p["page"]
        offset = start
        start += p["duration"]
        ticks = part_ticks(bv, p, offset, duration, interval)
        if not ticks:
            continue
        path = out / f"{bv}-P{page}.jsonl"
        n = 0
        with path.open("a+b") as f:
            f.seek(0)
            while line := f.readline():
                if not line.endswith(b"\n"):
                    f.truncate(f.tell() - len(line))
                    break
                row = json.loads(line)
                if row["second"] != ticks[n] or row["part_second"] != ticks[n] - offset:
                    raise ValueError("分P与断点不一致")
                remember(hits, row)
                n += 1
            count += len(ticks)
            video = Path(f"{bv}-{p['cid']}.m4s")
            if n < len(ticks):
                if not video.exists():
                    raise FileNotFoundError(video)
                if stop.is_set():
                    return
                w, h = map(
                    int,
                    sp.check_output(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-select_streams",
                            "v:0",
                            "-show_entries",
                            "stream=width,height",
                            "-of",
                            "csv=p=0",
                            str(video),
                        ],
                        stderr=log,
                    ).split(b","),
                )
                size = w * h * 3
                cmd = [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-ss",
                    str(ticks[n] - offset),
                    "-noautorotate",
                    "-i",
                    str(video),
                    "-an",
                    "-vf",
                    f"fps=1/{interval}:start_time=0:round=up",
                    "-frames:v",
                    str(len(ticks) - n),
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ]
                with sp.Popen(cmd, stdout=sp.PIPE, stderr=log) as proc:
                    try:
                        for i in range(n, len(ticks)):
                            if stop.is_set():
                                return
                            if i == n or i % 100 == 0:
                                print(f"{bv} P{page} {i}/{len(ticks)} 帧", flush=True)
                            raw = proc.stdout.read(size)
                            if len(raw) != size:
                                raise IOError(f"视频提前结束 P{page} {ticks[i]}s")
                            image = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
                            people = model.predict(image, include_features=True)
                            for person in people:
                                if person["outfit_status"] == "unknown":
                                    from asoul_vision.tracking import fingerprint

                                    person["signature"] = signature(image, person["box"])
                                    view = fingerprint(image, person["box"])[1:-1, 1:-1]
                                    raw_view = np.rint(view * 255).astype("uint8").tobytes()
                                    person["view"] = base64.b64encode(raw_view).decode("ascii")
                            sec = ticks[i] - offset
                            if people:
                                jpg = cache / f"{ticks[i]}.jpg"
                                Image.frombytes("RGB", (w, h), raw).save(
                                    jpg.with_suffix(".tmp"),
                                    "JPEG",
                                    quality=95,
                                    subsampling=0,
                                )
                                jpg.with_suffix(".tmp").replace(jpg)
                            row = dict(
                                bvid=bv,
                                page=page,
                                second=ticks[i],
                                part_second=sec,
                                people=people,
                            )
                            remember(hits, row)
                            f.write(
                                (
                                    json.dumps(
                                        row,
                                        ensure_ascii=False,
                                        default=lambda x: x.tolist(),
                                    )
                                    + "\n"
                                ).encode()
                            )
                            f.flush()
                        if proc.wait() != 0:
                            raise IOError("FFmpeg 解码失败")
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                f.flush()
                os.fsync(f.fileno())
        video.unlink(missing_ok=True)

    if stop.is_set():
        return
    cached_times = {item[0] for items in hits.values() for item in items}
    hits = grouped_hits(hits, interval)
    cards = gallery(bv, hits, cache)
    first = {k: [v[0][1], v[0][2]] for k, v in hits.items() if v[0][3]["outfit_id"]}
    write(
        result(job),
        json.dumps(
            dict(**job, parts=parts, frames=count, outfits=first, cards=cards),
            ensure_ascii=False,
        ).encode(),
    )
    for t in cached_times:
        (cache / f"{t}.jpg").unlink(missing_ok=True)


def prepare(job, request):
    bv = job["bvid"]
    parts = parts_for(bv, request)
    duration = sum(p["duration"] for p in parts)
    offset = 0
    for p in parts:
        start = offset
        offset += p["duration"]
        ticks = part_ticks(bv, p, start, duration, job["interval_seconds"])
        if not ticks:
            continue
        path = out / f"{bv}-P{p['page']}.jsonl"
        if path.exists() and path.read_bytes().count(b"\n") == len(ticks):
            continue
        video = Path(f"{bv}-{p['cid']}.m4s")
        if not video.exists():
            print("下载", bv, "P", p["page"], flush=True)
            info = request("video", bv, str(p["cid"]))
            p["video"] = info
            print("下载完成", bv, "P", p["page"], info["quality"],
                  f"{info['width']}×{info['height']}", info.get("frameRate"), "fps",
                  info.get("bandwidth"), "bps", flush=True)
        else:
            print("复用已有视频，未重新选画质", bv, "P", p["page"], flush=True)
    return parts


def download_lane(todo, ready, cancel):
    # One long-lived Node process per lane. The Python thread only relays messages.
    with sp.Popen(
        ["node", HERE / "bili.mjs", "worker"],
        stdin=sp.PIPE,
        stdout=sp.PIPE,
        encoding="utf8",
    ) as child:
        print("下载进程", child.pid, flush=True)

        def request(*args):
            if cancel.is_set():
                raise InterruptedError
            child.stdin.write(json.dumps(args) + "\n")
            child.stdin.flush()
            reply = json.loads(child.stdout.readline())
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply["data"]

        try:
            while not cancel.is_set():
                try:
                    job = todo.get_nowait()
                except queue.Empty:
                    break
                try:
                    ready.put((job, prepare(job, request), None))
                except Exception:
                    ready.put((job, None, traceback.format_exc()))
        finally:
            child.stdin.close()


def init_model(cancel):
    global model, stop
    stop = cancel
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import cv2
    from asoul_vision.pipeline import Pipeline

    cv2.setNumThreads(1)
    model = Pipeline()
    print("识别进程", os.getpid(), model.joint.get_providers()[0], flush=True)


def recognize_video(job, parts):
    with (out / (job["bvid"] + ".log")).open("a", encoding="utf8") as log:
        process(job, parts, log)


def run_batch(workers, downloads):
    with Path("process.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit("此批次已有处理任务") from exc
        run_queues(workers, downloads)


def run_queues(workers, downloads):
    out.mkdir(exist_ok=True)
    Path("parts").mkdir(exist_ok=True)
    todo = queue.Queue()
    ready = queue.Queue()
    # Older batches have 10-second checkpoints.
    interval = read(PLAN).get("interval_seconds", 10)
    if interval not in (5, 10):
        raise ValueError("无效抽帧间隔")
    for job in jobs():
        job["interval_seconds"] = interval
        if not result(job).exists():
            todo.put(job)
    total = todo.qsize()
    if not total:
        print("本批没有待处理录播")
        return
    ctx = mp.get_context("spawn")
    cancel = ctx.Event()
    pool = ProcessPoolExecutor(
        max_workers=workers, mp_context=ctx, initializer=init_model, initargs=(cancel,)
    )
    transfers = ThreadPoolExecutor(max_workers=downloads)
    tasks = {}
    failed = finished = 0

    def finish(bv, error=None):
        nonlocal failed, finished
        finished += 1
        if error:
            failed += 1
            with (out / (bv + ".log")).open("a", encoding="utf8") as log:
                print(error, file=log)
            print("失败", bv, "详见 results/" + bv + ".log")
        print("进度", finished, "/", total, "失败", failed, flush=True)

    try:
        lanes = [
            transfers.submit(download_lane, todo, ready, cancel)
            for _ in range(min(downloads, total))
        ]
        # Start all inference processes while the first downloads are in flight.
        warmup = [pool.submit(os.getpid) for _ in range(min(workers, total))]
        for task in warmup:
            task.result()
        while finished < total:
            for lane in lanes:
                if lane.done():
                    lane.result()
            try:
                job, parts, error = ready.get(timeout=0.3)
                if error:
                    finish(job["bvid"], error)
                else:
                    tasks[pool.submit(recognize_video, job, parts)] = job["bvid"]
            except queue.Empty:
                pass
            for task in wait(tasks, timeout=0, return_when=FIRST_COMPLETED).done:
                bv = tasks.pop(task)
                try:
                    task.result()
                except Exception:
                    finish(bv, traceback.format_exc())
                else:
                    finish(bv)
    finally:
        cancel.set()
        transfers.shutdown(cancel_futures=True)
        pool.shutdown(cancel_futures=True)
    if failed:
        raise SystemExit(1)
