"""Resident D435i binary inference over an authenticated Tailscale endpoint."""

import argparse
from door_net import Listener, SERVERS, server_context
import csv
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import secrets
import signal
import tempfile
from threading import Lock
import time
from urllib.parse import parse_qs, urlsplit
import sys
import zipfile

from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from door_rgb import DoorClassifier, HEIGHT, Letterbox, PRETRAINED_SHA256, WIDTH, digest

SENSOR_SIZE = (1280, 720)
MAX_IMAGE = 5 * 1024 * 1024
MAX_EXPORT = 1024 * 1024 * 1024


class Models:
    def __init__(self, device):
        self.device = device
        self.transform = Letterbox()
        self.mutex = Lock()
        self.catalog = {}
        backbone = None
        settings = json.loads((ROOT / "models.json").read_text())
        for entry in settings:
            path = ROOT.parent / entry["weights"]
            if not path.resolve().is_relative_to(ROOT.parent / "results"):
                raise ValueError("Model weights must be under results.")
            sha = digest(path)
            if "validation_threshold_file" in entry:
                threshold_file = ROOT.parent / entry["validation_threshold_file"]
                cutoff = json.loads(threshold_file.read_text())["selected"]["threshold"]
            else:
                cutoff = entry["threshold"]
            if not 0 < float(cutoff) < 1 or entry["input"] not in ("full", "roi"):
                raise ValueError("Invalid model threshold or image input.")
            if entry["kind"] == "official_full":
                model, info = DoorClassifier.from_saved(path, device=device)
                model.to(memory_format=torch.channels_last)
                assert [name.lower() for name in info["labels"]] == ["closed", "open"]
                assert info["pad_rgb"] == list(self.transform.pad)
                assert info["mean"] == self.transform.mean.flatten().tolist()
                assert info["std"] == self.transform.std.flatten().tolist()
            elif entry["kind"] == "frozen_binary":
                info = torch.load(path, map_location="cpu", weights_only=True)
                assert list(info["labels"]) == ["closed", "open"] and info["feature_norm"] == "l2"
                assert (info.get("input") == "reviewed_roi") == (entry["input"] == "roi")
                if entry["input"] == "roi":
                    assert cutoff == info["threshold_p_open"]
                if backbone is None:
                    backbone = DoorClassifier.pretrained().backbone.to(device, memory_format=torch.channels_last).eval()
                head = nn.Linear(info["input_features"], 1, dtype=torch.float64)
                head.load_state_dict(info["head"])
                model = (backbone, head.to(device).eval())
            else:
                raise ValueError("Unsupported model format.")
            assert tuple(info["input_width_height"]) == (WIDTH, HEIGHT)
            assert info["resize"] == "bicubic_letterbox_centered" and info["pretrained_sha256"] == PRETRAINED_SHA256
            fingerprint = hashlib.sha256(f"{sha}|{cutoff}|{entry['input']}".encode()).hexdigest()[:12]
            model_id = entry["slug"] + "-" + fingerprint
            public = {"id": model_id, "name": entry["name"], "input": entry["input"],
                      "threshold": cutoff, "weights_sha256": sha, "input_width": WIDTH, "input_height": HEIGHT}
            self.catalog[model_id] = (public, model)
            print(f"Loaded {model_id} on {device}", flush=True)

    def listed(self):
        return [public for public, _ in self.catalog.values()]

    @torch.inference_mode()
    def predict(self, model_id, raw, roi):
        public, model = self.catalog[model_id]
        started = time.perf_counter()
        buffer = io.BytesIO(raw)
        try:
            with Image.open(buffer) as image:
                if image.format != "PNG" or image.mode != "RGB" or image.size != SENSOR_SIZE:
                    raise ValueError("需要 1280×720 RGB PNG 原图。")
                image.load()
                if public["input"] == "roi":
                    if roi is None:
                        raise ValueError("当前模型需要先在本次原图上确认 ROI。")
                    patch = image.crop(roi)
                    buffer = io.BytesIO()
                    patch.save(buffer, format="PNG", compress_level=0)
                elif roi is not None:
                    raise ValueError("整图模型使用完整原图。")
        except (Image.DecompressionBombError, OSError) as error:
            raise ValueError("PNG 图像无法读取。") from error
        buffer.seek(0)
        tensor = self.transform(buffer).unsqueeze(0)
        with self.mutex:
            tensor = tensor.to(self.device, memory_format=torch.channels_last)
            if isinstance(model, tuple):
                backbone, head = model
                embedding = backbone(pixel_values=tensor).pooler_output
                value = head(F.normalize(embedding, dim=1).double()).sigmoid().item()
            else:
                value = model(tensor).float().softmax(dim=1)[0, 1].item()
        return {
            "model": public,
            "prediction": "open" if value >= public["threshold"] else "closed",
            "p_open": value, "p_closed": 1.0 - value,
            "inference_ms": round((time.perf_counter() - started) * 1000, 2),
        }


def parse_box(header):
    if header is None:
        return None
    parts = header.split(",")
    if len(parts) != 4:
        raise ValueError("ROI 需要 4 个原图像素坐标。")
    x, y, r, b = (int(part) for part in parts)
    if not (0 <= x <= r - 16 and r <= 1280 and 0 <= y <= b - 16 and b <= 720):
        raise ValueError("ROI 超出原图，或选框宽高不足 16 像素。")
    return x, y, r, b


def stage_archive(upload, size):
    directory = ROOT / "pending_training"
    directory.mkdir(mode=0o700, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    name = f"d435i_{stamp}_{secrets.token_hex(5)}.zip"
    with tempfile.NamedTemporaryFile(prefix=".upload-", dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            remaining = size
            while remaining:
                block = upload.read(min(remaining, 128 * 1024))
                if not block:
                    raise ValueError("导出包上传未完成。")
                stream.write(block)
                remaining -= len(block)
            stream.flush()
            os.fsync(stream.fileno())
            with zipfile.ZipFile(temporary) as archive:
                index = archive.infolist()
                names = {entry.filename for entry in index}
                manifest_name = "pending_training/metadata.csv"
                if len(names) != len(index) or manifest_name not in names:
                    raise ValueError("待训练包目录结构无效。")
                if any(entry.compress_type != zipfile.ZIP_STORED for entry in index):
                    raise ValueError("待训练包编码无效。")
                manifest = archive.getinfo(manifest_name)
                if manifest.file_size > 8 * 1024 * 1024:
                    raise ValueError("导出清单过大，请按模型或批次分开导出。")
                with archive.open(manifest) as raw:
                    rows = list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")))
                expected = set()
                for row in rows:
                    path = Path(row.get("image_path", ""))
                    if (row.get("review") != "approved" or len(path.parts) != 5
                            or path.parts[0] != "images" or ".." in path.parts
                            or path.suffix != ".png"):
                        raise ValueError("导出包仅接受通过审核的原分辨率 PNG。")
                    item = "pending_training/" + path.as_posix()
                    expected.add(item)
                    with archive.open(item) as opened:
                        header = opened.read(24)
                    if (header[:8] != b'\x89PNG\r\n\x1a\n'
                            or header[16:24] != (1280).to_bytes(4, "big") + (720).to_bytes(4, "big")):
                        raise ValueError("导出图片尺寸无效。")
                    # Optional human-reviewed crop, separate from the model's inference ROI.
                    if row.get("crop_path") or row.get("crop_roi"):
                        relative = Path("crops", *path.parts[1:]).as_posix()
                        if row.get("crop_path") != relative:
                            raise ValueError("裁剪图路径与原图不匹配。")
                        box = json.loads(row.get("crop_roi") or "null")
                        if not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box):
                            raise ValueError("裁剪坐标无效。")
                        box = parse_box(",".join(map(str, box)))
                        other = "pending_training/" + relative
                        expected.add(other)
                        if max(archive.getinfo(k).file_size for k in (item,other)) > MAX_IMAGE:
                            raise ValueError("原图或裁剪图过大。")
                        try:
                            with Image.open(io.BytesIO(archive.read(item))) as raw, Image.open(io.BytesIO(archive.read(other))) as crop:
                                if (crop.format != "PNG" or crop.mode != "RGB" or raw.mode != "RGB"
                                        or crop.size != (box[2]-box[0],box[3]-box[1])
                                        or raw.crop(box).tobytes() != crop.tobytes()):
                                    raise ValueError("裁剪图与原图坐标不符。")
                        except (OSError, Image.DecompressionBombError) as exc:
                            raise ValueError("无法读取裁剪图。") from exc
                if not rows or len(rows) != len({row["image_path"] for row in rows}) or names != expected | {manifest_name}:
                    raise ValueError("导出包图片与清单不一致。")
                if len({row.get("model_id") for row in rows}) != 1:
                    raise ValueError("每个导出包必须来自同一模型版本。")
            temporary.replace(directory / name)
            return {"file": name, "samples": len(rows), "directory": str(directory)}
        finally:
            temporary.unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(20)
        super().setup()

    def log_message(self, *_):
        pass

    def reply(self, status, result):
        data = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except ConnectionError:
            pass

    def authorized(self):
        expected = "Bearer " + self.server.token
        if not secrets.compare_digest(self.headers.get("Authorization", "").encode(), expected.encode()):
            self.reply(403, {"error": "推理接口凭据无效。"})
            return False
        return True

    def do_GET(self):
        if not self.authorized():
            return
        if urlsplit(self.path).path == "/v1/models":
            self.reply(200, {"models": self.server.models.listed(), "device": str(self.server.models.device)})
        else:
            self.reply(404, {"error": "接口不存在。"})

    def do_POST(self):
        if not self.authorized():
            return
        url = urlsplit(self.path)
        if url.path == "/v1/roi-sync":
            from roi_inbox import receive, LIMIT
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= size <= 2*LIMIT+32769 or self.headers.get_content_type() != "application/octet-stream":
                    raise ValueError("提交格式或大小无效。")
                data = self.rfile.read(size)
                if len(data) != size:
                    raise ValueError("上传中断。")
                self.reply(200, receive(data))
            except (KeyError,TypeError,ValueError) as error:
                self.reply(422, {"error":str(error)})
            except OSError as error:
                print("ROI sync:",error,flush=True)
                self.reply(503, {"error":"写入 server 失败，请检查可用空间。"})
            return
        if url.path == "/v1/stage-approved":
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= size <= MAX_EXPORT or self.headers.get_content_type() != "application/zip":
                    raise ValueError("请提交小于等于 1 GiB 的待训练 ZIP。")
                self.reply(201, stage_archive(self.rfile, size))
            except (ValueError, KeyError, zipfile.BadZipFile) as error:
                self.reply(422, {"error": str(error)})
            except OSError as error:
                print(f"Stage export: {error}", flush=True)
                self.reply(503, {"error": "待训练包未能保存，请检查服务器磁盘。"})
            return
        if url.path != "/v1/predict":
            self.reply(404, {"error": "接口不存在。"})
            return
        model_id = parse_qs(url.query).get("model", [""])[0]
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= MAX_IMAGE or self.headers.get_content_type() != "image/png":
                raise ValueError("请发送 RGB PNG 原图。")
            roi = parse_box(self.headers.get("X-D435i-ROI"))
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("图像传输不完整。")
            if model_id not in self.server.models.catalog:
                self.reply(404, {"error": "指定模型版本未加载。"})
                return
            result = self.server.models.predict(model_id, raw, roi)
            self.reply(200, result)
        except ValueError as error:
            self.reply(422, {"error": str(error)})
        except (OSError, RuntimeError) as error:
            print(f"Inference: {error}", flush=True)
            self.reply(503, {"error": "推理暂时不可用，记录将在服务恢复后重试。"})


def stop(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", help="单地址调试，仅显式指定时使用")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    token = (ROOT / ".inference.key").read_text().strip()
    if len(token) < 32:
        parser.error("Missing inference access key.")
    hosts=(args.host,) if args.host else SERVERS
    tls=server_context() if not args.host or args.host in SERVERS else None
    with Listener(ThreadingHTTPServer, hosts, args.port, Handler, tls) as network:
        models = Models(torch.device(device))
        def setup(server):
            server.models=models
            server.token=token
        signal.signal(signal.SIGTERM, stop)
        print(f"Ready: {network.port}, {len(models.catalog)} resident versions",flush=True)
        try:
            network.serve(setup)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
