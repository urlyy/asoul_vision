"""Incremental recording maintenance. Run from a checkout with the project Python."""

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SITE = ROOT / "site/recordings.json"
PLAN = Path("batch.json")
STATE = Path("review-decisions.json")
TZ = dt.timezone(dt.timedelta(hours=8))


def read(p):
    return json.loads(p.read_bytes())


def write(p, data):
    tmp = p.with_suffix(".new")
    tmp.write_bytes(data)
    tmp.replace(p)


def bili(*args):
    return json.loads(sp.check_output(["node", HERE / "bili.mjs", *map(str, args)]))


def exclusions():
    tags = read(HERE.parent / "exclude_title.json")
    if not isinstance(tags, list) or not all(
        isinstance(t, str) and (
            t in ("向晚", "珈乐", "【突击", "【鸣潮", "【1D", "【归环", "【0D") or re.fullmatch(r"【[^【】]+】", t)
        ) for t in tags
    ):
        raise ValueError("exclude_title.json 含未支持的成员名、标签前缀或不完整标签")
    return tags


def partition(batch, tags):
    keep, excluded = [], []
    for job in batch["jobs"] + batch.get("excluded", []):
        target = excluded if any(t in job["title"] for t in tags) else keep
        target.append(job)
    batch["jobs"] = sorted(keep, key=lambda j: (j["date"], j.get("pubtime") or 0), reverse=True)
    batch["excluded"] = excluded
    print("标题过滤", len(excluded), "保留", len(keep))
    write(PLAN, json.dumps(batch, ensure_ascii=False, indent=2).encode())


def scan(args):
    if any(Path.cwd().iterdir()):
        raise SystemExit("工作目录非空，请指定新的 --work，避免覆盖审核结果")
    tags = exclusions()
    batch = bili("scan", args.pages)
    batch["interval_seconds"] = 5
    titles = {x["title"]: x["bvid"] for x in read(SITE)}
    for job in batch["jobs"]:
        job["date"] = dt.datetime.fromtimestamp(job["pubtime"], TZ).date().isoformat()
        if job["title"] in titles:
            job["same_title"] = titles[job["title"]]
    partition(batch, tags)
    for job in batch["jobs"]:
        print(job["bvid"], job["up"], job["title"], job.get("same_title", ""))
    print("新增", len(batch["jobs"]), PLAN.resolve())


def jobs():
    batch = read(PLAN)["jobs"]
    if len({j["bvid"] for j in batch}) != len(batch) or any(
        not re.fullmatch(r"BV[A-Za-z0-9]{10}", j["bvid"]) for j in batch
    ):
        raise ValueError("批次BV号错误或重复")
    tags = exclusions()
    return [j for j in batch if not any(t in j["title"] for t in tags)]


def result(job):
    return Path("results") / (job["bvid"] + ".json")


def positions(rows, flags):
    catalog = read(ROOT / "catalog/outfits.json")
    points = {}
    for row in rows:
        bv = row["bvid"]
        lengths = {p["page"]: p["duration"] for p in row["parts"]}
        for card in row["cards"]:
            key = bv + "/" + card["id"]
            decision = flags.get(key, {})
            if decision.get("status") != 1:
                continue
            oid = decision["id"]
            i = decision["first"]
            if (
                oid not in catalog
                or type(i) is not int
                or not 0 <= i < len(card["frames"])
            ):
                raise ValueError(key)
            frame = card["frames"][i]
            point = [frame["page"], frame["part_second"]]
            if (
                point != decision["position"]
                or frame["image"] != decision["image"]
                or not 0 <= point[1] < lengths[point[0]]
            ):
                raise ValueError("首图已变化，请重新确认 " + key)
            dest = points.setdefault(bv, {})
            dest[oid] = min(point, dest.get(oid, point))
    return points


def merge(args):
    raw = SITE.read_bytes()
    old = json.loads(raw)
    known = {x["bvid"] for x in old}
    flags = read(STATE) if STATE.exists() else {}
    new = []
    pending = []
    deferred = []
    for job in jobs():
        bv = job["bvid"]
        if bv in known:
            continue
        if not result(job).exists():
            pending.append(bv)
            continue
        row = read(result(job))
        if row["bvid"] != bv:
            raise ValueError(bv)
        unresolved = [
            c
            for c in row["cards"]
            if flags.get(bv + "/" + c["id"], {}).get("status") not in (1, 2)
        ]
        if unresolved:
            # Defer the entire recording. An imported BV is skipped on later merges.
            if args.defer_unknown and all(c.get("unknown") for c in unresolved):
                deferred.append(bv)
            else:
                pending.append(bv)
            continue
        outfits = positions([row], flags).get(bv)
        if outfits:
            new.append(
                dict(
                    bvid=bv,
                    date=job["date"],
                    title=job["title"],
                    up=job["up"],
                    outfits=dict(sorted(outfits.items())),
                )
            )
        else:
            print("无确认衣款，跳过", bv)
    print(
        "新增录播",
        len(new),
        "衣款位置",
        sum(len(j["outfits"]) for j in new),
        "未完成",
        pending,
        "暂缓整场入库",
        deferred,
    )
    if pending and args.apply:
        raise SystemExit("请先完成本批审核或明确从批次排除例外项")
    if not new:
        return
    merged = sorted(old + new, key=lambda j: j["date"], reverse=True)
    data = (
        "[\n"
        + ",\n".join(
            json.dumps(j, ensure_ascii=False, separators=(",", ":")) for j in merged
        )
        + "\n]\n"
    ).encode()
    sys.path.insert(0, str(ROOT / "tools"))
    import build_site

    with tempfile.TemporaryDirectory() as tmp:
        build_site.SITE = Path(tmp)
        (Path(tmp) / SITE.name).write_bytes(data)
        build_site.recording_pages(
            [{"id": oid} for oid in read(ROOT / "catalog/outfits.json")]
        )
    if not args.apply:
        return
    if SITE.read_bytes() != raw:
        raise SystemExit("清单已修改，请重新检查")
    write(Path("before-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S") + ".json"), raw)
    fonts(data, raw)


def fonts(data=None, original=None):
    # Keep the current list and fonts intact if the upstream font server is down.
    if data is None:
        original = data = SITE.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp) / "site"
        staging.mkdir()
        (staging / "recordings.json").write_bytes(data)
        for name in ("index.html", "gallery.js", "style.css"):
            shutil.copyfile(SITE.parent / name, staging / name)
        (Path(tmp) / "catalog").mkdir()
        shutil.copyfile(
            ROOT / "catalog/outfits.json", Path(tmp) / "catalog/outfits.json"
        )
        sp.run(["uv", "run", HERE / "fonts.py", staging], cwd=ROOT, check=True)
        if SITE.read_bytes() != original:
            raise SystemExit("建站时清单已修改，请重新检查")
        for font in (staging / "fonts").iterdir():
            write(SITE.parent / "fonts" / font.name, font.read_bytes())
        if original != data:
            write(SITE, data)
    sp.run(
        [sys.executable, "tools/build_site.py", ".private/recording-preview"],
        cwd=ROOT,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="五人录播增量审核，--work 指定仓库外的独立批次目录"
    )
    parser.add_argument("--work", type=Path)
    sub = parser.add_subparsers(dest="cmd", required=True)
    index = sub.add_parser("index", help="按空间投稿、搜索或系列链接分页导出录播清单")
    index.add_argument("url")
    index.add_argument("--keyword", help="标题必须包含的完整字串，默认使用链接中的关键词")
    index.add_argument("--cached-only", action="store_true", help="仅汇总已保存的页")
    sub.add_parser("scan", help="从最新扫到每人第一条已收录BV").add_argument(
        "--pages", type=int, choices=range(1, 6), default=2
    )
    sub.add_parser("filter", help="按最新词表重筛当前批次")
    run = sub.add_parser("process", help="按当前会话最高画质下载并识别，重跑续接本批",
                         description="逐分 P 下载当前会话最高画质的纯视频流，同档优先高码率。重跑复用已有视频和断点。")
    run.add_argument(
        "--downloads",
        type=int,
        choices=range(1, 5),
        default=3,
        help="独立Node下载进程数",
    )
    run.add_argument(
        "--workers", type=int, choices=range(1, 5), default=3, help="独立识别进程数"
    )
    run.add_argument("--gpu-lib", type=Path, help="可选，桌面版GPU环境的site-packages")
    sub.add_parser("review", help="打开本机审核网页")
    merge_cmd = sub.add_parser("merge", help="默认预检；--apply 写入、更新字体并建站")
    merge_cmd.add_argument("--apply", action="store_true")
    merge_cmd.add_argument("--defer-unknown", action="store_true", help="仅剩未知款待审时暂缓该场录播")
    sub.add_parser("fonts", help="单独更新字体并建站")
    args = parser.parse_args()
    if args.cmd == "fonts":
        return fonts()
    if not args.work:
        parser.error("请指定 --work")
    work = args.work.resolve()
    if work.is_relative_to(ROOT):
        parser.error("录播工作目录必须在仓库外")
    if args.cmd in ("scan", "index"):
        work.mkdir(parents=True, exist_ok=True)
    if getattr(args, "gpu_lib", None):
        sys.path.insert(1, str(args.gpu_lib.resolve()))
        os.environ["ZV_REQUIRE_CUDA"] = "1"
    if args.cmd not in ("scan", "index") and not (work / PLAN).is_file():
        parser.error("未找到批次，请先 scan")
    os.chdir(work)
    sys.path.insert(0, str(ROOT / "src"))
    if args.cmd == "index":
        from recording_index import collect
        return collect(args, bili, exclusions(), read(SITE), write)
    if args.cmd == "scan":
        return scan(args)
    if args.cmd == "filter":
        return partition(read(PLAN), exclusions())
    if args.cmd == "merge":
        return merge(args)
    if args.cmd == "review":
        import review

        return review.serve()
    from recognize import run_batch

    run_batch(args.workers, args.downloads)


if __name__ == "__main__":
    main()
