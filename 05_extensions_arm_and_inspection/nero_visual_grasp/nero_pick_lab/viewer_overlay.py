"""Timestamp-matched wrist picture and grasp feedback for the passive Viewer."""
import json
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from math import isfinite

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 320, 240
MARGIN = 12
DISPLAY_MAX_AGE = 0.8
PANEL_HEIGHT = 386
DISPLAY_CACHE_LIMIT = 8
COLORS = {"red": "#ff6f75", "green": "#6aee9d", "blue": "#74baff"}
FONT = ImageFont.load_default(size=12)
TITLE_FONT = ImageFont.load_default(size=15)
BACKGROUND = "#111923"
MUTED = "#b6c7d8"


def compose_panel(pixels, stamp, detections, description):
    panel = Image.new("RGB", (WIDTH, PANEL_HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(panel)
    draw.text((9, 5), "Eye-in-Hand", fill="white", font=TITLE_FONT)
    top = 26

    if pixels is not None:
        frame = Image.fromarray(pixels)
        frame.thumbnail((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        left = (WIDTH - frame.width) // 2
        image_top = top + (HEIGHT - frame.height) // 2
        panel.paste(frame, (left, image_top))
        sx = frame.width / pixels.shape[1]
        sy = frame.height / pixels.shape[0]
        for item in detections:
            color = COLORS[item["color"]]
            x, y, w, h = item["bbox_xywh"]
            u, v = item["center_uv"]
            x0, y0 = left + round(x * sx), image_top + round(y * sy)
            x1 = left + round((x + w - 1) * sx)
            y1 = image_top + round((y + h - 1) * sy)
            u, v = left + round(u * sx), image_top + round(v * sy)
            draw.rectangle((x0, y0, x1, y1), outline=color, width=2)
            for length, fill, width in ((7, "#101820", 3), (6, color, 1)):
                draw.line((u - length, v, u + length, v), fill=fill, width=width)
                draw.line((u, v - length, u, v + length), fill=fill, width=width)
            label_y = max(image_top + 1, y0 - 16)
            draw.rectangle((x0, label_y, x0 + 44, label_y + 15), fill=BACKGROUND)
            draw.text((x0 + 3, label_y), item["color"].upper(), fill=color, font=FONT)

    if stamp is None:
        draw.text((12, 130), "Waiting for wrist RGB", fill=MUTED, font=FONT)
    else:
        draw.text((9, 7 + top + HEIGHT), f"Frame {stamp[0]}.{stamp[1]:09d}",
                  fill=MUTED, font=FONT)
    draw.text((9, 23 + top + HEIGHT), description, fill=MUTED, font=FONT)
    for y, item in enumerate(detections):
        at = 39 + top + HEIGHT + y * 26
        color = item["color"]
        camera = " ".join(f"{v:+.3f}" for v in item["camera_xyz"])
        world = " ".join(f"{v:+.3f}" for v in item["world_xyz"])
        draw.text((9, at), f"{color.upper()}  camera_optical  {camera}", fill=COLORS[color], font=FONT)
        draw.text((9, at + 12), f"         world                {world}", fill="white", font=FONT)
    return np.asarray(panel)


class ViewerOverlay:
    def __init__(self, viewer, refresh_scene):
        self.viewer = viewer
        self.refresh_scene = refresh_scene
        self.frames = OrderedDict()
        self.metadata = OrderedDict()
        self.phase = "DETECTING"
        self.target = "-"
        self.latest_result = "-"
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wrist-overlay")
        self.future = None
        self.requested = None
        self.requested_timing = None
        self.panel = None
        self.rendered_timing = None
        self.had_match = False
        self.rendered = None
        self.presented = None
        self.last_text = None
        self.next_sync = 0.

    def connect(self, node):
        from std_msgs.msg import String

        self.logger = node.get_logger()
        node.create_subscription(String, "/nero_lab/vision/detections", self.on_metadata, 10)

    def is_running(self):
        return self.viewer.is_running()

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)

    def on_frame(self, stamp, pixels, captured_at):
        self.frames[(stamp.sec, stamp.nanosec)] = (captured_at, pixels)
        if len(self.frames) > DISPLAY_CACHE_LIMIT:
            self.frames.popitem(last=False)

    def on_metadata(self, msg):
        try:
            data = json.loads(msg.data)
            stamp = tuple(data["stamp"])
            if (len(stamp) != 2 or any(type(value) is not int for value in stamp)
                    or data["frame_id"] != "camera_optical" or data["world_frame_id"] != "world"
                    or not isinstance(data["detections"], list)):
                return
            self.metadata[stamp] = data
            if len(self.metadata) > DISPLAY_CACHE_LIMIT:
                self.metadata.popitem(last=False)
        except (ValueError, KeyError, TypeError):
            self.logger.warning("Ignoring invalid wrist vision metadata")

    def begin(self, color):
        self.target = color.upper()
        self.phase = "PLANNING"

    def finish(self, result, stopped):
        state = "OK" if result["success"] else result["reason"]
        self.latest_result = f"{result['color'].upper()} {state}: {result['detail']}"
        self.phase = "STOPPED" if stopped else "DETECTING"

    def update_panel(self, now):
        if self.future is not None:
            if not self.future.done():
                return
            try:
                self.panel = self.future.result()
                self.rendered = self.requested
                self.rendered_timing = self.requested_timing
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                self.logger.warning(f"Cannot draw wrist vision metadata: {exc}")
                self.metadata.pop(self.requested[0], None)
                self.requested = None
            self.future = None

        stamp = None
        pixels = None
        detections = []
        timing = None
        description = "RGB-D vision idle"
        if self.frames:
            stamp = next(reversed(self.frames))
            captured_at, pixels = self.frames[stamp]
            if now - captured_at > DISPLAY_MAX_AGE:
                description = "Camera frame expired"
            else:
                description = ("Vision result expired" if self.had_match
                               else "Waiting for matching vision data")
                # Keep the pixels and metadata of the newest complete capture
                # together until another complete capture arrives or it expires.
                for key in reversed(self.frames):
                    when, rgb = self.frames[key]
                    if now - when > DISPLAY_MAX_AGE:
                        break
                    data = self.metadata.get(key)
                    if data is None or (data.get("height"), data.get("width")) != rgb.shape[:2]:
                        continue
                    self.had_match = True
                    stamp, pixels = key, rgb
                    detections = data["detections"]
                    description = "XYZ in metres" if detections else "No target in this frame"
                    timing = (when, data.get("processing_ms"), data.get("capture_to_result_ms"))
                    break

        signature = (stamp, description)
        if signature != self.requested:
            self.requested = signature
            self.requested_timing = timing
            self.future = self.worker.submit(compose_panel, pixels, stamp, detections, description)

    def vision_timing(self, now):
        if self.presented is None or self.rendered_timing is None:
            return ("-", "-", "-")
        captured_at, compute_ms, ready_ms = self.rendered_timing
        age_ms = max(0, round((now - captured_at) * 20) * 50)

        def format_ms(value):
            if isinstance(value, (float, int)) and isfinite(value) and value >= 0:
                return f"{value:.1f} ms"
            return "-"

        return (format_ms(compute_ms), format_ms(ready_ms), f"{age_ms} ms")

    def sync(self, now=None, *, force=False):
        if now is None:
            now = time.monotonic()
        if (not force and now < self.next_sync) or not self.is_running():
            return
        if not force:
            self.next_sync = now + 1 / 25
        # Never wait for the overlay worker on the simulation thread.
        self.update_panel(now)
        rect = self.viewer.viewport
        if rect is not None and rect.width >= WIDTH + 2 * MARGIN and rect.height >= PANEL_HEIGHT + 2 * MARGIN:
            location = (rect.left + rect.width - WIDTH - MARGIN,
                        rect.bottom + rect.height - PANEL_HEIGHT - MARGIN)
            shown = (self.rendered, location)
            if self.panel is not None and self.presented != shown:
                self.viewer.set_images((mj.MjrRect(*location, WIDTH, PANEL_HEIGHT), self.panel))
                self.presented = shown
        elif self.presented is not None:
            self.viewer.clear_images()
            self.presented = None

        text = (self.phase, self.target, self.latest_result, *self.vision_timing(now))
        if text != self.last_text:
            self.viewer.set_texts((mj.mjtFontScale.mjFONTSCALE_150,
                                   mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                                   "State\nTarget\nLast grasp\nVision compute\nCapture to result\nDisplayed result age",
                                   "\n".join(text)))
            self.last_text = text
        if not force:
            self.refresh_scene()
            self.viewer.sync()
