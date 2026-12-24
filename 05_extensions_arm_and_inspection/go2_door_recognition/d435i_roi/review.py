"""Serve the D435i rectangle review tool and export approved full-resolution crops."""

import argparse
from datetime import datetime, timezone
import fcntl
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import secrets
import signal
import tempfile
from threading import RLock
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from prepare import MANIFEST, RAW, ROOT, sha256

MIN_EDGE = 16


def atomic_file(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".",
                                     suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    serialized = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    atomic_file(path, lambda stream: stream.write(serialized))


class Conflict(ValueError):
    pass


class Store:
    def __init__(self, directory):
        self.directory = directory
        self.path = directory / "annotations.json"
        proposals = json.loads((ROOT / "proposals.json").read_text(encoding="utf-8"))
        assert proposals["manifest_sha256"] == sha256(MANIFEST)
        self.metadata = {key: value for key, value in proposals.items() if key != "images"}
        self.order = tuple(row["id"] for row in proposals["images"])
        self.items = {row["id"]: row for row in proposals["images"]}
        self.cursor = self.order[0]
        if self.path.is_file():
            prior = json.loads(self.path.read_text(encoding="utf-8"))
            assert prior["manifest_sha256"] == proposals["manifest_sha256"]
            assert {row["id"]: row["sha256"] for row in prior["images"]} == {
                row["id"]: row["sha256"] for row in proposals["images"]
            }
            self.cursor = prior["cursor"]
            self.items = {item["id"]: item for item in prior["images"]}
        else:
            self.items = {
                item_id: {**item, "roi": item["suggested_roi"], "status": "pending",
                          "revision": 0, "crop_path": None, "updated_at_utc": None}
                for item_id, item in self.items.items()
            }
            self.persist()
        for item in self.items.values():
            if item["status"] == "approved":
                expected = self.crop_name(item, item["roi"])
                assert item["crop_path"] == expected
                output = self.directory / expected
                if not output.is_file():
                    self.export(item, item["roi"], output)

    def persist(self, cursor=None, item=None):
        rows = [item if item and item["id"] == key else self.items[key] for key in self.order]
        write_json(self.path, {**self.metadata, "cursor": cursor or self.cursor, "images": rows})
        if cursor:
            self.cursor = cursor
        if item:
            self.items[item["id"]] = item

    def state(self):
        return {"items": [self.items[key] for key in self.order],
                "rules": self.metadata["rules"], "cursor": self.cursor}

    def source(self, item_id):
        path = (RAW / self.items[item_id]["image_path"]).resolve()
        if not path.is_relative_to(RAW):
            raise ValueError("原图路径不在数据目录内。")
        return path

    @staticmethod
    def crop_name(item, roi):
        source = Path(item["image_path"])
        coordinates = "_".join(map(str, roi))
        output = source.with_name(f"{source.stem}__roi_{coordinates}.png")
        return (Path("crops") / item["split"] / output).as_posix()

    def export(self, item, roi, output):
        with Image.open(self.source(item["id"])) as image:
            crop = image.crop(tuple(roi))
            atomic_file(output, lambda stream: crop.save(stream, format="PNG", compress_level=3))

    def set_cursor(self, item_id):
        if item_id != self.cursor:
            self.persist(cursor=item_id)

    def update(self, body):
        item_id = body.get("id")
        op = body.get("op")
        if not isinstance(item_id, str) or item_id not in self.items:
            raise ValueError("图片编号无效。")
        if op not in ("confirm", "draft", "reset", "skip"):
            raise ValueError("操作无效。")
        item = self.items[item_id]
        if type(body.get("revision")) is not int or body["revision"] != item["revision"]:
            raise Conflict("该图片的标注已在其他窗口修改，请刷新后继续。")
        roi = item["suggested_roi"] if op == "reset" else body.get("roi", item["roi"])
        if not isinstance(roi, list) or len(roi) != 4 or any(type(v) is not int for v in roi):
            raise ValueError("请输入原图像素坐标。")
        x1, y1, x2, y2 = roi
        if not (0 <= x1 <= x2 - MIN_EDGE and x2 <= item["width"]
                and 0 <= y1 <= y2 - MIN_EDGE and y2 <= item["height"]):
            raise ValueError("选框超出原图范围，或宽高不足 16 像素。")
        if op == "draft" and roi == item["roi"]:
            return item
        status = {"confirm": "approved", "skip": "skipped", "draft": "pending", "reset": "pending"}[op]
        crop = self.crop_name(item, roi) if status == "approved" else None
        updated = {**item, "roi": roi, "status": status, "crop_path": crop,
                   "revision": item["revision"] + 1,
                   "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        previous = item["crop_path"]
        if crop:
            self.export(item, roi, self.directory / crop)
        try:
            self.persist(cursor=item_id, item=updated)
        except OSError:
            if crop and crop != previous:
                (self.directory / crop).unlink(missing_ok=True)
            raise
        if previous and previous != crop:
            try:
                (self.directory / previous).unlink(missing_ok=True)
            except OSError as error:
                print(f"Cleanup {previous}: {error}", flush=True)
        return updated


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        self.request.settimeout(12)
        super().setup()

    def log_message(self, *_args):
        pass

    def send(self, status, body=b"", media="text/plain; charset=utf-8", headers=None):
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionError, TimeoutError):
            pass

    def json(self, status, value):
        self.send(status, json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def authorized(self, url):
        if self.headers.get("Host", "") not in self.server.hosts:
            self.json(403, {"error": "访问地址无效。"})
            return False
        token = self.server.token
        if not token:
            return True
        if self.command == "GET" and url.path == "/":
            key = parse_qs(url.query).get("key", [""])[0]
            if secrets.compare_digest(key.encode(), token.encode()):
                self.send(303, headers={"Location": "/", "Set-Cookie":
                          f"d435i_roi={token}; Path=/; HttpOnly; SameSite=Strict"})
                return False
        try:
            cookie = SimpleCookie(self.headers.get("Cookie", "")).get("d435i_roi")
            if cookie and secrets.compare_digest(cookie.value.encode(), token.encode()):
                return True
        except CookieError:
            pass
        self.json(403, {"error": "请使用启动终端打印的完整访问地址。"})
        return False

    def do_GET(self):
        url = urlsplit(self.path)
        if not self.authorized(url):
            return
        store = self.server.store
        if url.path == "/":
            self.send(200, self.server.page, "text/html; charset=utf-8")
        elif url.path == "/api/state":
            with self.server.lock:
                data = store.state()
            self.json(200, data)
        elif url.path == "/image" or url.path == "/crop":
            item_id = parse_qs(url.query).get("id", [""])[0]
            try:
                with self.server.lock:
                    if url.path == "/image":
                        path = store.source(item_id)
                    else:
                        crop = store.items[item_id]["crop_path"]
                        path = store.directory / crop if crop else None
                if path is None:
                    raise FileNotFoundError
                self.send(200, path.read_bytes(), "image/png")
            except (KeyError, ValueError, OSError):
                self.json(404, {"error": "图片不可用。"})
        else:
            self.send(404)

    def do_POST(self):
        url = urlsplit(self.path)
        if not self.authorized(url):
            self.close_connection = True
            return
        origin = self.headers.get("Origin")
        if ((origin is not None and origin != "http://" + self.headers["Host"]) or
                self.headers.get("Sec-Fetch-Site") == "cross-site"):
            self.close_connection = True
            self.json(403, {"error": "请从标注界面操作。"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096 or self.headers.get_content_type() != "application/json":
                self.close_connection = True
                raise ValueError("请求格式无效。")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("请求格式无效。")
            store = self.server.store
            with self.server.lock:
                if url.path == "/api/edit":
                    result = {"item": store.update(body)}
                elif url.path == "/api/cursor":
                    item_id = body.get("id")
                    if not isinstance(item_id, str) or item_id not in store.items:
                        raise ValueError("图片编号无效。")
                    store.set_cursor(item_id)
                    result = {"cursor": item_id}
                else:
                    self.send(404)
                    return
            self.json(200, result)
        except Conflict as error:
            self.json(409, {"error": str(error)})
        except ValueError as error:
            self.json(400, {"error": str(error)})
        except OSError as error:
            print(error, flush=True)
            self.json(500, {"error": "保存失败，请检查服务器磁盘空间和权限。"})


def stop(_signal, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description="D435i ROI 审核")
    parser.add_argument("--host", type=IPv4Address, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8772)
    parser.add_argument("--review-dir", default="review", help="项目下的审核输出目录名")
    args = parser.parse_args()
    if args.host.is_unspecified or args.host.is_multicast:
        parser.error("请使用指定 IPv4 地址。")
    directory = ROOT / args.review_dir
    if Path(args.review_dir).name != args.review_dir or directory.resolve().parent != ROOT:
        parser.error("审核目录必须位于项目下。")
    directory.mkdir(exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "该审核目录已被运行中的服务使用。\n")
        with ThreadingHTTPServer((str(args.host), args.port), Handler) as server:
            server.store = Store(directory)
            server.lock = RLock()
            server.page = (ROOT / "review.html").read_bytes()
            ip, port = server.server_address
            host = f"{ip}:{port}"
            server.hosts = {host}
            server.token = ""
            if not args.host.is_loopback:
                # A service reload can reuse the token from the running session.
                server.token = os.environ.get("D435I_ROI_ACCESS_TOKEN") or secrets.token_urlsafe(24)
            if args.host.is_loopback:
                server.hosts.add(f"localhost:{port}")
            print(f"ROI 审核 http://{host}/" + ("?key=" + server.token if server.token else ""), flush=True)
            print(f"审核数据 {directory}", flush=True)
            signal.signal(signal.SIGTERM, stop)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()

