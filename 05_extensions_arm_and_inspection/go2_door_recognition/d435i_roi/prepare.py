"""Generate image-specific review rectangles from visible door landmarks."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "deepdoors2_dinov3_binary" / "results" / "d435i_indoor_01"
RAW = SOURCE / "input"
MANIFEST = SOURCE / "splits.csv"
WIDTH, HEIGHT = 1280, 720
REF_W, REF_H = 256, 144
RULES = {
    "single_edge": "保留非铰链侧门板边缘、相邻门框、相邻门板面及可见门槛。",
    "double_seam": "包含中间接缝、两侧门板及相对位置，保留可见门槛。",
    "open_structure": "包含可见开口、相邻门框及辨别状态所需的门板，保留门槛附近结构。",
}


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def reference_edge(image, upper_x, lower_x, bottom):
    # Refine only within five reference pixels of the visible edge landmark.
    gray = image.resize((REF_W, REF_H), Image.Resampling.LANCZOS).convert("L")
    pixels = gray.load()
    best_shift, best_score = 0, 0
    for shift in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5):
        strengths = []
        for y in range(10, bottom - 10, 3):
            x = round(upper_x + (lower_x - upper_x) * y / bottom) + shift
            if 1 <= x < REF_W - 1:
                strengths.append(abs(pixels[x + 1, y] - pixels[x - 1, y]))
        if not strengths:
            continue
        strengths.sort()
        score = strengths[len(strengths) // 2]
        if score > best_score:
            best_score, best_shift = score, shift
    return upper_x + best_shift, lower_x + best_shift


def proposed_roi(image, kind, state, landmarks):
    first, second, bottom = landmarks
    floor_margin = 13
    if state == "open":
        horizontal = 12 if kind == "single" else 11
        x1, x2 = first - horizontal, second + horizontal
        rule = "open_structure"
    else:
        first, second = reference_edge(image, first, second, bottom)
        left, right = (30, 54) if kind == "single" else (58, 58)
        x1, x2 = min(first, second) - left, max(first, second) + right
        rule = "single_edge" if kind == "single" else "double_seam"
    roi = [
        max(0, math.floor(x1 * WIDTH / REF_W)), 0,
        min(WIDTH, math.ceil(x2 * WIDTH / REF_W)),
        min(HEIGHT, math.ceil((bottom + floor_margin) * HEIGHT / REF_H)),
    ]
    assert 0 <= roi[0] < roi[2] <= WIDTH and 0 < roi[3] <= HEIGHT
    return roi, rule


def main():
    config = json.loads((ROOT / "landmarks.json").read_text())
    actual = sha256(MANIFEST)
    assert actual == config["manifest_sha256"], "Source split manifest changed."
    with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({row["image_path"] for row in rows}) == 108
    groups = defaultdict(list)
    for row in rows:
        assert row["side"] == "inside"
        groups[row["door_type"] + "/" + row["state"]].append(row)
    assert set(groups) == set(config["groups"])
    records = []
    for combo, group in groups.items():
        kind, state = combo.split("/")
        fixed = config["groups"][combo]
        assert len(fixed) == len(group)
        for index, (row, anchor) in enumerate(zip(sorted(group, key=lambda r: r["timestamp_utc"]), fixed), 1):
            relative = Path(row["image_path"])
            assert len(relative.parts) == 4 and relative.parts[:3] == (kind, "inside", state)
            path = RAW / relative
            assert path.resolve().is_relative_to(RAW) and sha256(path) == row["sha256"]
            with Image.open(path) as image:
                image.load()
                assert image.format == "PNG" and image.mode == "RGB" and image.size == (WIDTH, HEIGHT)
                roi, rule = proposed_roi(image, kind, state, anchor)
            records.append({
                "id": f"{kind[0].upper()}{state[0].upper()}{index:02d}", **row,
                "width": WIDTH, "height": HEIGHT, "rule": rule, "suggested_roi": roi,
            })
    records.sort(key=lambda row: (row["timestamp_utc"], row["id"]))
    assert len({row["id"] for row in records}) == len(records)
    proposals = {
        "format": "D435i ROI v1", "width_height": [WIDTH, HEIGHT],
        "bbox": "[x_min, y_min, x_max, y_max] in source pixels; maximum endpoints exclusive",
        "source_root": str(RAW), "source_manifest": str(MANIFEST), "manifest_sha256": actual,
        "rules": RULES, "images": records,
    }
    temp = ROOT / ".proposals.json.new"
    temp.write_text(json.dumps(proposals, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(ROOT / "proposals.json")
    print(f"Generated {len(records)} source-checked rectangle proposals, splits={dict(Counter(r['split'] for r in records))}")


if __name__ == "__main__":
    main()

