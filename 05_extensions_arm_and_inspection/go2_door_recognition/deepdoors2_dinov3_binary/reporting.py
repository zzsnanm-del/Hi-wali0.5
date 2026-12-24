"""Evaluation tables and small, dependency-free PNG reports."""

import csv
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from door_rgb import LABELS


def csv_write(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_write(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def safe_div(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def metrics(labels, predictions, samples):
    matrix = np.bincount(labels * 2 + predictions, minlength=4).reshape(2, 2)
    scores = []
    for index, name in enumerate(LABELS):
        true_positive = int(matrix[index, index])
        support = int(matrix[index].sum())
        precision = safe_div(true_positive, int(matrix[:, index].sum()))
        recall = safe_div(true_positive, support)
        scores.append(dict(precision=precision, recall=recall,
                           f1=safe_div(2 * precision * recall, precision + recall), support=support))
    original_results = {}
    for label in ("Closed", "Open", "Semi-open"):
        positions = [idx for idx, sample in enumerate(samples) if sample.original_name == label]
        correct = sum(int(labels[idx] == predictions[idx]) for idx in positions)
        original_results[label] = {"correct": correct, "total": len(positions),
                                   "recognition_rate": safe_div(correct, len(positions))}
    return {
        "accuracy": safe_div(int(np.trace(matrix)), len(labels)),
        "macro_precision": float(np.mean([item["precision"] for item in scores])),
        "macro_recall": float(np.mean([item["recall"] for item in scores])),
        "macro_f1": float(np.mean([item["f1"] for item in scores])),
        "per_binary_class": dict(zip(LABELS, scores)),
        "original_class": original_results,
        "labels": list(LABELS),
        "confusion_matrix_rows_true_columns_predicted": matrix.tolist(),
    }


def font(size, bold=False):
    path = "/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold.ttf" if bold else ".ttf")
    return ImageFont.truetype(path, size) if Path(path).is_file() else ImageFont.load_default()


INK = "#172d43"
MUTED = "#476477"
NAVY = "#17658b"
ORANGE = "#b24c31"
GRID = "#d9e5ea"
BG = "#f5f8fa"


def curves(history, output):
    image = Image.new("RGB", (1440, 1030), BG)
    draw = ImageDraw.Draw(image)
    draw.text((52, 28), "DeepDoors2 RGB  |  DINOv3 ConvNeXt-Tiny", font=font(34, True), fill=INK)
    draw.text((52, 79), "Stage 1: linear head only   /   Stage 2: last backbone stage + head",
              font=font(20), fill=MUTED)
    series = [("Cross-entropy loss", "train_loss", "val_loss", None),
              ("Accuracy", "train_accuracy", "val_accuracy", 1),
              ("Macro F1", "train_macro_f1", "val_macro_f1", 1)]
    boundary = sum(row["stage"] == "linear" for row in history)
    for block, (title, train_key, val_key, top) in enumerate(series):
        x0, y0 = 115, 176 + block * 274
        x1, y1 = 1370, y0 + 200
        if top is None:
            top = max(0.1, max(max(row[train_key], row[val_key]) for row in history) * 1.08)
        draw.rectangle((x0, y0, x1, y1), fill="white", outline=GRID)
        draw.text((x0, y0 - 40), title, font=font(22, True), fill=INK)
        for tick in range(5):
            y = y1 - round((y1 - y0) * tick / 4)
            draw.line((x0, y, x1, y), fill=GRID)
            draw.text((34, y - 9), f"{top * tick / 4:.2f}", font=font(16), fill=MUTED)

        def epoch_x(epoch):
            return x0 + (epoch - 1) * (x1 - x0) / max(1, len(history) - 1)

        cut = epoch_x(boundary + 0.5)
        if 0 < boundary < len(history):
            for y in range(y0, y1, 10):
                draw.line((cut, y, cut, min(y + 5, y1)), fill=MUTED)
        for key, color in ((train_key, NAVY), (val_key, ORANGE)):
            points = [(epoch_x(i), y1 - (y1 - y0) * row[key] / top) for i, row in enumerate(history, 1)]
            if len(points) > 1:
                draw.line(points, fill=color, width=3)
            for x, y in points:
                draw.ellipse((x-3, y-3, x+3, y+3), fill=color)
        for epoch in sorted({1, boundary, boundary + 1, len(history), *range(5, len(history), 5)}):
            if 1 <= epoch <= len(history):
                draw.text((epoch_x(epoch)-6, y1 + 12), str(epoch), font=font(15), fill=MUTED)
        draw.text((x1 - 220, y0 - 39), "Train", font=font(17, True), fill=NAVY)
        draw.text((x1 - 125, y0 - 39), "Validation", font=font(17, True), fill=ORANGE)
    image.save(output)


def confusion(stages, output):
    image = Image.new("RGB", (1120, 534), BG)
    draw = ImageDraw.Draw(image)
    draw.text((42, 21), "Official test set  |  Confusion matrices", font=font(31, True), fill=INK)
    for panel, name in enumerate(("linear", "stage4")):
        x = 40 + panel * 545
        matrix = stages[name]["test"]["confusion_matrix_rows_true_columns_predicted"]
        draw.text((x, 87), "Frozen backbone" if name == "linear" else "Fine-tuned last stage",
                  font=font(22, True), fill=INK)
        draw.text((x + 179, 125), "Predicted label", font=font(17), fill=MUTED)
        draw.text((x, 178), "Actual", font=font(16), fill=MUTED)
        for i in range(2):
            draw.text((x + 166 + i * 166, 157), LABELS[i], font=font(18, True), fill=INK)
            draw.text((x + 3, 252 + i * 116), LABELS[i], font=font(18, True), fill=INK)
            for j in range(2):
                value = matrix[i][j]
                ratio = safe_div(value, sum(matrix[i]))
                bx, by = x + 115 + j * 166, 194 + i * 116
                color = tuple(round(239 + (p - 239) * ratio) for p in (32, 104, 143))
                draw.rectangle((bx, by, bx + 160, by + 108), fill=color)
                text_color = "white" if ratio >= 0.65 else INK
                draw.text((bx + 17, by + 18), str(value), font=font(32, True), fill=text_color)
                draw.text((bx + 17, by + 63), f"{ratio:.1%} of actual", font=font(15), fill=text_color)
        eval_metrics = stages[name]["test"]
        draw.text((x, 448), f"Accuracy {eval_metrics['accuracy']:.2%}   Macro F1 {eval_metrics['macro_f1']:.2%}",
                  font=font(19), fill=INK)
    draw.text((42, 501), "Rows: actual labels   |   Columns: predictions", font=font(16), fill=MUTED)
    image.save(output)


def error_grid(rows, source_paths, stage, output):
    ranked = sorted((row for row in rows if row["prediction"] != row["target"]),
                    key=lambda row: (-row["confidence"], row["sample"]))
    selected = ranked[:24]
    columns = 4
    width, height = 276, 209
    rows_count = max(1, (len(selected) + columns - 1) // columns)
    image = Image.new("RGB", (columns * width + 24, 104 + rows_count * height), BG)
    draw = ImageDraw.Draw(image)
    heading = "Frozen backbone" if stage == "linear" else "Fine-tuned last stage"
    draw.text((15, 18), f"{heading}  |  official test errors", font=font(27, True), fill=INK)
    draw.text((15, 59), f"{len(ranked)} errors total · {len(selected)} highest-confidence errors shown",
              font=font(17), fill=MUTED)
    if not selected:
        draw.text((15, 125), "No test errors", font=font(22), fill=INK)
    for index, row in enumerate(selected):
        x = 12 + (index % columns) * width
        y = 94 + (index // columns) * height
        with Image.open(source_paths[row["sample"]]) as original:
            source = ImageOps.exif_transpose(original).convert("RGB")
        thumb = ImageOps.contain(source, (width - 20, 140), Image.Resampling.LANCZOS)
        draw.rectangle((x, y, x + width - 12, y + 143), fill="#e5eef2")
        image.paste(thumb, (x + (width - 12 - thumb.width)//2, y + (142-thumb.height)//2))
        info = f"{row['original_class']} -> {row['prediction']}  {row['confidence']:.1%}"
        draw.text((x + 3, y + 149), info, font=font(14, True), fill=INK)
        draw.text((x + 3, y + 172), Path(row["sample"]).name, font=font(14), fill=MUTED)
    image.save(output)


def summary_html(path, output):
    stages = output["stages"]
    best = output["best_stage"]
    rows = []
    for name in ("linear", "stage4"):
        for split in ("val", "test"):
            phase = stages[name]
            m = phase[split]
            scores = m["per_binary_class"]["Open"]
            semi = m["original_class"]["Semi-open"]
            labels = ("冻结 Backbone", "最后 Stage 微调")
            numbers = [m["accuracy"], scores["precision"], scores["recall"], scores["f1"], m["macro_f1"]]
            prefix = [labels[0 if name=="linear" else 1], split, str(phase["best_epoch"])]
            rows.append("<tr>" + "".join(f"<td>{html.escape(value)}</td>" for value in prefix)
                        + "".join(f"<td>{value:.2%}</td>" for value in numbers)
                        + f"<td>{semi['correct']}/{semi['total']} ({semi['recognition_rate']:.2%})</td></tr>")

    block = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DeepDoors2 RGB 二分类实验</title>
<style>
:root{font:16px/1.65 system-ui;color:#172d43;background:#eef4f7}body{max-width:1200px;margin:auto;padding:28px}
section,header{background:white;border:1px solid #dae4eb;padding:24px;margin-bottom:16px}
h1,h2,p{margin:0 0 14px}table{border-collapse:collapse;width:100%;font-size:14px}
td,th{text-align:left;padding:9px 10px;border-bottom:1px solid #dae4eb}th{background:#eef4f7}
img{width:100%;height:auto}a{color:#115477} .scroll{overflow:auto}
</style><body><header><h1>DeepDoors2 RGB 门状态二分类</h1>
<p>沿用官方 train / val / test。训练 2,400 张、验证 300 张、测试 300 张。二分类标签为 Closed 与 Open，原始 Semi-open 映射为 Open。输入为 512×288，完整 RGB 画面经等比缩放后居中填充。</p>
<p>DeepDoors2 官方划分 ·
Meta 官方预训练权重</p></header>
<section><h2>验证和官方测试结果</h2>
<p>以验证集 Macro F1 选择每阶段的最佳轮次和最终模型，平局依次比较 Accuracy 和交叉熵。Precision、Recall、F1 以 Open 为正类。Semi-open 识别率表示原标签为 Semi-open 的样本中被判为 Open 的比例。</p>
<div class="scroll"><table><thead><tr><th>训练方法</th><th>划分</th><th>最佳轮次</th><th>Accuracy</th>
<th>Precision</th><th>Recall</th><th>F1</th><th>Macro F1</th><th>Semi-open</th></tr></thead><tbody>"""
    block += "\n".join(rows) + "</tbody></table></div>"
    block += (
        f"<p>最终选用<strong>{'冻结 Backbone' if best=='linear' else '最后 Stage 微调'}</strong>模型。"
        "权重为 <code>best_model.pt</code>。测试集用于对两个已选定的阶段模型做最终评估。</p>"
    )
    exact = output["cross_split_exact_duplicates"]
    shared = sum(count for key, count in exact.items() if {"train", "test"} <= set(key.split(" + ")))
    block += "<p>跨划分相同文件哈希统计为 " + html.escape(json.dumps(exact,ensure_ascii=False)) + "。"
    if shared:
        block += f"其中 {shared} 组图像在训练和测试中均有字节完全相同的文件。以上结果按官方划分报告，重复图像限制了对独立泛化能力的判断。"
    block += "</p></section>"
    block += """<section><h2>训练曲线</h2><img src="training_curves.png" alt="训练和验证曲线">
<p>阶段 2 从阶段 1 的最优检查点继续，解冻最后一个 ConvNeXt Stage 和分类头。固定层的特征在内存中复用。</p></section>
<section><h2>官方测试集混淆矩阵</h2><img src="test_confusion.png" alt="两阶段混淆矩阵"></section>
<section><h2>官方测试集错误样本</h2>
<img src="errors_linear.png" alt="冻结 Backbone 错误样本">
<img src="errors_stage4.png" alt="最后 Stage 微调错误样本">
<p><a href="linear_test_predictions.csv">冻结 Backbone 逐样本结果</a> ·
<a href="stage4_test_predictions.csv">最后 Stage 微调逐样本结果</a> ·
<a href="metrics.json">详细指标</a> · <a href="history.csv">训练历史</a></p></section></body></html>"""
    path.write_text(block, encoding="utf-8")
