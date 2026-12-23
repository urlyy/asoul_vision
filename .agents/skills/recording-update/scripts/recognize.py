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


def remember(hits, row):
    for person in {x["outfit_id"]: x for x in row["people"]}.values():
        hits.setdefault(person["outfit_id"], []).append(
            (row["second"], row["page"], row["part_second"], person)
        )


def gallery(bv, hits, cache):
    cards = []
    folder = Path("images") / bv
    folder.mkdir(parents=True, exist_ok=True)
    for oid, items in hits.items():
        person = items[0][3]
        frames = []
        for i in sorted({0, (len(items) - 1) // 2, len(items) - 1}):
            t, page, sec, _ = items[i]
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
                    else "中间",
                    second=t,
                    page=page,
                    part_second=sec,
                    image=dest.as_posix(),
                )
            )
        cards.append(
            dict(
                id=oid,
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
                            people = model.predict(
                                np.frombuffer(raw, np.uint8).reshape(h, w, 3)
                            )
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
    cards = gallery(bv, hits, cache)
    first = {k: [v[0][1], v[0][2]] for k, v in hits.items()}
    write(
        result(job),
        json.dumps(
            dict(**job, parts=parts, frames=count, outfits=first, cards=cards),
            ensure_ascii=False,
        ).encode(),
    )
    for t in {item[0] for items in hits.values() for item in items}:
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
            height = request("video", bv, str(p["cid"]))
            print("下载完成", bv, p["page"], height, flush=True)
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
