import json
import re
import webbrowser
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from cli import jobs, result, read, write, positions, STATE, ROOT, HERE
from asoul_vision.catalog import MEMBERS

catalog = read(ROOT / "catalog/outfits.json")
lock = threading.Lock()
frames = {}


def snapshot():
    global frames
    # Results appear atomically while recognition continues.
    rows, missing = [], []
    for job in jobs():
        path = result(job)
        if not path.exists():
            missing.append(job)
            continue
        row = read(path)
        if row["bvid"] != job["bvid"]:
            raise ValueError(path)
        rows.append(row)
    frames = {v["bvid"] + "/" + c["id"]: c["frames"] for v in rows for c in v["cards"]}
    return rows, missing


def decisions():
    return read(STATE) if STATE.exists() else {}


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, mime="application/json", code=200):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header(
            "Cache-Control",
            "private, max-age=86400" if mime == "image/jpeg" else "no-store",
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            return self.reply(
                (HERE / "review.html").read_bytes(), "text/html; charset=utf-8"
            )
        if self.path == "/site-positions.json":
            with lock:
                rows, _ = snapshot()
                flags = decisions()
            return self.reply(positions(rows, flags))
        if self.path == "/data":
            with lock:
                rows, missing = snapshot()
                flags = decisions()
            return self.reply(
                dict(
                    rows=rows,
                    missing=missing,
                    flags=flags,
                    catalog=catalog,
                    members=MEMBERS,
                )
            )
        if re.fullmatch(r"/images/BV\w{10}/\d+\.jpg", self.path):
            f = Path(self.path[1:])
            if f.is_file():
                return self.reply(f.read_bytes(), "image/jpeg")
        self.send_error(404)

    def do_POST(self):
        if (
            self.path != "/edit"
            or self.headers.get("Origin") != url
            or self.headers.get("Content-Type") != "application/json"
        ):
            return self.send_error(403)
        try:
            data = json.loads(
                self.rfile.read(min(512, int(self.headers["Content-Length"])))
            )
            key = data["key"]
            oid, status = data["id"], data["status"]
            if (
                key not in frames
                or (oid not in catalog and not (
                    status in (0, 2) and key.split("/")[-1] == oid and oid.startswith("unknown-")
                ))
                or type(status) is not int
                or status not in (0, 1, 2)
            ):
                raise ValueError
        except Exception:
            return self.send_error(400)
        with lock:
            flags = decisions()
            first = data.get("first", flags.get(key, {}).get("first", 0))
            if type(first) is not int or not 0 <= first < len(frames[key]):
                return self.send_error(400)
            f = frames[key][first]
            flags[key] = dict(
                id=oid,
                status=status,
                first=first,
                position=[f["page"], f["part_second"]],
                image=f["image"],
            )
            write(STATE, json.dumps(flags, ensure_ascii=False, indent=2).encode())
        self.reply(flags[key])

    def log_message(self, *a):
        pass


def serve():
    global url
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = "http://127.0.0.1:" + str(server.server_port)
    print("审核页面", url, "关闭本窗口即停止网页服务")
    threading.Timer(0.5, webbrowser.open, args=[url]).start()
    server.serve_forever()
