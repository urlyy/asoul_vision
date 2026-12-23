"""Read-only Bilibili space/series inventory. Keep each snapshot in its own work directory."""

import csv
import datetime as dt
import io
import json
from pathlib import Path
import re
import subprocess
import time
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from urllib.parse import parse_qs, urlsplit

TZ = dt.timezone(dt.timedelta(hours=8))


def event(title, published):
    """Match dated replay titles without treating the upload day as the live date."""
    text = unicodedata.normalize("NFKC", title)
    official = re.search(r"(20\d\d)年(\d{1,2})月(\d{1,2})日\d{1,2}点场", text)
    date = official or re.search(
        r"(?<!\d)(?:((?:20)?2\d)\s*[.-]+\s*)?(\d{1,2})\s*[.-]+\s*(\d{1,2})(?!\d)", text
    )
    if not date:
        return None, topic_key(text)
    year, month, day = date.groups()
    if year and len(year) == 2:
        year = "20" + year
    try:
        live = dt.date(int(year or published[:4]), int(month), int(day))
        if not year and live > dt.date.fromisoformat(published[:10]):
            live = live.replace(year=live.year - 1)
    except ValueError:
        return None, ""
    body = text[:date.start()] if official else text[date.end():]
    return live, topic_key(body)


def topic_key(body):
    body = re.sub(r"【[^】]*】", "", body)
    key = re.sub(r"[\W_]", "", body.casefold())
    return re.sub(r"(?:4k)?(?:纯|无)?弹幕版?$", "", key).removeprefix("asoul").replace("周年纪念直播", "周年直播")


def index_event(row, by_date, by_topic):
    day, topic = event(row["title"], row["date"])
    if day and topic:
        by_date[day].append((topic, row["bvid"]))
    if len(topic) >= 4:
        by_topic[topic].append((day, dt.date.fromisoformat(row["date"][:10]), row["bvid"]))


def nearby(title, stamp, by_topic):
    day, topic = event(title, stamp)
    when = day or dt.date.fromisoformat(stamp[:10])
    return " ".join(
        bv for live, posted, bv in by_topic.get(topic, ())
        if (not day or not live) and abs((when - (live or posted)).days) <= 7
    )


def related(title, stamp, by_date):
    day, topic = event(title, stamp)
    if not day or not topic:
        return ""
    matches = []
    for other, bv in by_date[day]:
        if (other == topic or
                (min(len(topic), len(other)) >= 2 and (topic in other or other in topic)) or
                (min(len(topic), len(other)) >= 4 and SequenceMatcher(None, topic, other).ratio() >= 0.74)):
            matches.append(bv)
    return " ".join(matches)


def source(url, keyword=None):
    u = urlsplit(url)
    match = re.fullmatch(r"/([1-9]\d*)/(?:lists/([1-9]\d*)|upload/video|search)/?", u.path)
    if u.scheme != "https" or u.netloc != "space.bilibili.com" or not match:
        raise ValueError("请提供空间投稿、搜索或系列链接")
    mid, series = match.groups()
    query = parse_qs(u.query)
    if series and query.get("type") != ["series"]:
        raise ValueError("系列链接需要 type=series")
    if keyword is None:
        keyword = query.get("keyword", [""])[0]
    if u.path.rstrip("/").endswith("/search") and not keyword.strip():
        raise ValueError("搜索链接缺少关键词")
    return dict(mid=mid, series_id=series, keyword=keyword)


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["标题", "投稿时间（北京时间）", "BV号", "视频链接", "状态", "对应BV或命中标签"])
    for title, stamp, bv, status, detail in rows:
        if title.lstrip().startswith(("=", "+", "-", "@")):
            title = "'" + title
        writer.writerow([title, stamp, bv, "https://www.bilibili.com/video/" + bv, status, detail])
    return stream.getvalue().encode("utf-8-sig")


def collect(args, bili, tags, site, write):
    config = source(args.url, args.keyword)
    folder = Path("pages")
    folder.mkdir(exist_ok=True)
    meta = Path("source.json")
    if meta.exists() and json.loads(meta.read_bytes()) != config:
        raise ValueError("来源或关键词不同，请使用新目录")
    if not meta.exists():
        if any(folder.iterdir()):
            raise ValueError("已有分页但缺少来源信息，请使用新目录")
        write(meta, json.dumps(config, ensure_ascii=False).encode())
    known = {r["bvid"] for r in site}
    titles = {r["title"]: r["bvid"] for r in site}
    by_date = defaultdict(list)
    by_topic = defaultdict(list)
    for row in site:
        index_event(row, by_date, by_topic)
    seen, rows = set(), []
    pn, total, size = 1, None, None
    fetched = False
    while True:
        path = folder / f"{pn}.json"
        if path.exists():
            data = json.loads(path.read_bytes())
        elif args.cached_only:
            break
        else:
            if fetched:
                time.sleep(30 if not config["series_id"] else 1)
            for attempt in range(4):
                try:
                    data = bili("index", json.dumps(dict(config, pn=pn)))
                    break
                except subprocess.CalledProcessError:
                    if attempt == 3:
                        raise
                    time.sleep(60 * (attempt + 1))
            fetched = True
        page, entries = data["page"], data["list"]["vlist"]
        if total is None:
            total, size = page["count"], page["ps"]
        if (page["pn"], page["ps"], page["count"]) != (pn, size, total) or size <= 0:
            raise ValueError("分页或总数变化，请另建目录重新查询")
        if len(entries) != min(size, total - (pn - 1) * size):
            raise ValueError(f"第 {pn} 页数量异常")
        for item in entries:
            bv, title = item["bvid"], item["title"]
            if str(item["mid"]) != config["mid"] or not re.fullmatch(r"BV[A-Za-z0-9]{10}", bv):
                raise ValueError(f"第 {pn} 页投稿归属异常")
            stamp = (dt.datetime.fromtimestamp(item["created"], TZ).isoformat(" ")[:19]
                     if "created" in item else dt.date.fromisoformat(item["date"]).isoformat())
            hit = next((tag for tag in tags if tag in title), "")
            if config["keyword"] not in title:
                state, detail = "关键词不符", ""
            elif hit:
                state, detail = "过滤", hit
            elif bv in known or bv in seen:
                state, detail = "已收录" if bv in known else "重复BV", bv
            elif title in titles:
                state, detail = "同名待核", titles[title]
            elif matches := related(title, stamp, by_date):
                state, detail = "同日近题待核", matches
            elif matches := nearby(title, stamp, by_topic):
                state, detail = "缺直播日期同题待核", matches
            else:
                state, detail = "候选", ""
                titles[title] = bv
                index_event(dict(title=title, date=stamp, bvid=bv), by_date, by_topic)
            seen.add(bv)
            rows.append((title, stamp, bv, state, detail))
        if not path.exists():
            write(path, json.dumps(data, ensure_ascii=False).encode())
        if pn * size >= total:
            break
        pn += 1
    complete = len(rows) == total and len(seen) == total
    prefix = "" if complete else "部分-"
    candidates = [r for r in rows if r[3] == "候选"]
    write(Path(prefix + "候选.csv"), csv_bytes(candidates))
    write(Path(prefix + "待核.csv"), csv_bytes([r for r in rows if r[3].endswith("待核")]))
    write(Path(prefix + "核对.csv"), csv_bytes(rows))
    print("已读取", len(rows), "/", total, "不同BV", len(seen), "候选", len(candidates))
    if not complete:
        print("结果不完整，请检查分页和重复 BV")
        if not args.cached_only:
            raise SystemExit(1)
