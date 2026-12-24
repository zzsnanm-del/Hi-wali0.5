"""Go2 巡检门体状态二分类（关闭 / 打开）DINOv3 ConvNeXt-Tiny 训练与对照脚本。

训练策略：
  1. cache_features : 冻结 DINOv3 主干前段特征并缓存（含首批输出与直接前向一致性校验），
                      采用 512×288 居中 Letterbox 缩放以保留门框纵横比；
  2. 两阶段对照     : 阶段一仅训练线性分类头（linear probe），阶段二解冻 Stage-4 联合微调，
                      均使用 AdamW + 余弦退火调度与 bfloat16 混合精度；
  3. 严格按验证集 Macro-F1 / Accuracy / Loss 选取最优权重并原子落盘，避免测试集泄露。
"""

import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import transformers

from door_rgb import (
    DATA, HEIGHT, LABELS, PRETRAINED_SHA256, ROOT, WIDTH, DoorClassifier, DoorImages, Letterbox, audit_rgb,
)
from reporting import confusion, csv_write, curves, error_grid, json_write, metrics, summary_html


def mixed_precision(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


@torch.no_grad()
def cache_features(model, samples, transform, device, batch_size, workers, include_embeddings):
    loader = DataLoader(
        DoorImages(samples, transform), batch_size=batch_size,
        num_workers=workers, pin_memory=device.type == "cuda", shuffle=False,
    )
    model.eval()
    prefix_batches, embeddings = [], []
    for batch, images in enumerate(loader):
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        with mixed_precision(device):
            prefix = model.prefix(images)
            if include_embeddings:
                embedding = model.embed(prefix)
                if batch == 0:
                    direct = model.backbone(pixel_values=images).pooler_output
                    torch.testing.assert_close(embedding, direct, rtol=.02, atol=.015)
                embeddings.append(embedding.float().cpu())
        prefix_batches.append(prefix.cpu())
    prefix = torch.cat(prefix_batches).contiguous(memory_format=torch.channels_last)
    return prefix, torch.cat(embeddings) if include_embeddings else None


def run_pass(model, features, samples, device, batch_size, fine_tune, optimizer=None):
    training = optimizer is not None
    model.train_phase(training, fine_tune)
    actual = torch.tensor([sample.label for sample in samples])
    order = torch.randperm(len(samples)) if training else torch.arange(len(samples))
    probabilities = torch.empty((len(samples), 2), dtype=torch.float32, device=device)
    total_loss = torch.zeros((), dtype=torch.float32, device=device)
    with torch.set_grad_enabled(training):
        for indices in order.split(batch_size):
            inputs = features[indices].to(device, non_blocking=True)
            if fine_tune:
                inputs = inputs.contiguous(memory_format=torch.channels_last)
            expected = actual[indices].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with mixed_precision(device):
                logits = model.classify(inputs, fine_tune)
                loss = F.cross_entropy(logits.float(), expected)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.detach() * len(indices)
            probabilities[indices.to(device)] = logits.detach().float().softmax(dim=1)
    predicted = probabilities.argmax(dim=1).cpu().numpy()
    values = metrics(actual.numpy(), predicted, samples)
    values["loss"] = total_loss.item() / len(samples)
    if not math.isfinite(values["loss"]):
        raise RuntimeError("Non-finite loss")
    return values, probabilities.cpu().numpy()


def best_key(values):
    return (values["macro_f1"], values["accuracy"], -values["loss"])


def save_weights(path, model, stage, epoch, validation, transform):
    data = {
        "stage": stage,
        "epoch": epoch,
        "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        "backbone_config": model.backbone.config.to_dict(),
        "pretrained_sha256": PRETRAINED_SHA256,
        "input_width_height": [WIDTH, HEIGHT],
        "resize": "bicubic_letterbox_centered",
        "pad_rgb": list(transform.pad),
        "mean": transform.mean.flatten().tolist(),
        "std": transform.std.flatten().tolist(),
        "labels": list(LABELS),
        "validation": validation,
    }
    pending = path.with_suffix(".tmp")
    torch.save(data, pending)
    pending.replace(path)


def train_phase(model, stage, features, inventory, device, args, history, out, transform):
    fine_tune = stage == "stage4"
    model.configure(fine_tune)
    if fine_tune:
        optimizer = torch.optim.AdamW([
            {"params": model.stage4.parameters(), "lr": args.stage_lr},
            {"params": model.head.parameters(), "lr": args.tune_head_lr},
        ], weight_decay=.01)
        epochs = args.stage_epochs
        batch = args.tune_batch
    else:
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.linear_lr, weight_decay=.01)
        epochs = args.linear_epochs
        batch = args.linear_batch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"{stage}: {count:,} parameters trainable, {epochs} epochs", flush=True)
    selected = None
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        lr = optimizer.param_groups[0]["lr"]
        train, _ = run_pass(model, features["train"], inventory["train"], device, batch, fine_tune, optimizer)
        val, _ = run_pass(model, features["val"], inventory["val"], device, batch, fine_tune)
        scheduler.step()
        history.append({
            "stage": stage, "epoch": epoch, "learning_rate": lr,
            **{f"train_{key}": train[key] for key in ("loss", "accuracy", "macro_f1")},
            **{f"val_{key}": val[key] for key in ("loss", "accuracy", "macro_f1")},
        })
        csv_write(out / "history.csv", history)
        if selected is None or best_key(val) > best_key(selected["val"]):
            save_weights(out / f"{stage}_best.pt", model, stage, epoch, val, transform)
            selected = {"best_epoch": epoch, "trainable_params": count, "val": val}
        print(f"{stage} {epoch}/{epochs} | loss {train['loss']:.4f}/{val['loss']:.4f} "
              f"| val acc {val['accuracy']:.4f} | val macro F1 {val['macro_f1']:.4f} "
              f"| {time.monotonic()-started:.1f}s", flush=True)
    return selected


def load_phase(model, checkpoint, device):
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"])
    return model.to(device)


def rows_for(probabilities, samples):
    rows = []
    for sample, row in zip(samples, probabilities):
        prediction = int(row.argmax())
        rows.append({
            "sample": sample.path.relative_to(DATA).as_posix(),
            "original_class": sample.original_name, "target": LABELS[sample.label],
            "prediction": LABELS[prediction], "confidence": float(row[prediction]),
            "p_closed": float(row[0]), "p_open": float(row[1]),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="DeepDoors2 RGB binary classification with official DINOv3")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--image-batch", type=int, default=48)
    parser.add_argument("--linear-epochs", type=int, default=16)
    parser.add_argument("--stage-epochs", type=int, default=12)
    parser.add_argument("--linear-batch", type=int, default=64)
    parser.add_argument("--tune-batch", type=int, default=32)
    parser.add_argument("--linear-lr", type=float, default=.003)
    parser.add_argument("--stage-lr", type=float, default=.00008)
    parser.add_argument("--tune-head-lr", type=float, default=.0005)
    args = parser.parse_args()
    if min(args.linear_epochs, args.stage_epochs, args.image_batch, args.linear_batch, args.tune_batch) < 1:
        parser.error("Epoch and batch counts must be positive")
    if not torch.cuda.is_available():
        parser.error("The project's shared PyTorch CUDA environment is unavailable")
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported():
        parser.error("Selected GPU does not support bfloat16")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(4)

    inventory, exact_duplicates = audit_rgb()
    out = (args.out or ROOT / "results" / datetime.now(timezone.utc).strftime("door-rgb-%Y%m%dT%H%M%SZ")).resolve()
    if not out.is_relative_to(ROOT / "results"):
        parser.error("Output must be under this project's results directory")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results: {out}", flush=True)
    transform = Letterbox()
    model = DoorClassifier.pretrained().to(device, memory_format=torch.channels_last)
    model.configure(False)
    parameters = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
    json_write(out / "config.json", {
        **parameters, "image_width_height": [WIDTH, HEIGHT], "padding_rgb": list(transform.pad),
        "backbone": "facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
        "official_weight_sha256": PRETRAINED_SHA256, "python": platform.python_version(),
        "torch": str(torch.__version__), "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "precision": "bfloat16 CUDA autocast",
        "data_counts": {key: len(rows) for key, rows in inventory.items()},
        "cross_split_exact_duplicates": exact_duplicates,
    })
    csv_write(out / "rgb_manifest.csv", [{
        "split": split, "original_class": item.original_name, "target": LABELS[item.label],
        "relative_path": item.path.relative_to(DATA).as_posix(), "sha256": item.digest,
    } for split, samples in inventory.items() for item in samples])
    prefix, linear = {}, {}
    for split in ("train", "val"):
        prefix[split], linear[split] = cache_features(
            model, inventory[split], transform, device, args.image_batch, args.workers, include_embeddings=True
        )
        print(f"Cached frozen {split} features for {len(inventory[split])} images", flush=True)

    history = []
    stages = {
        "linear": train_phase(model, "linear", linear, inventory, device, args, history, out, transform)
    }
    del linear
    load_phase(model, out / "linear_best.pt", device)
    stages["stage4"] = train_phase(model, "stage4", prefix, inventory, device, args, history, out, transform)
    del prefix
    best_stage = max(stages, key=lambda stage: best_key(stages[stage]["val"]))
    os.link(out / f"{best_stage}_best.pt", out / "best_model.pt")

    print(f"Best validation stage: {best_stage}. Evaluating official held-out test split.", flush=True)
    test_prefix, _ = cache_features(
        model, inventory["test"], transform, device, args.image_batch, args.workers, include_embeddings=False
    )
    source_paths = {item.path.relative_to(DATA).as_posix(): item.path for item in inventory["test"]}
    for stage in stages:
        load_phase(model, out / f"{stage}_best.pt", device)
        model.configure(False)
        test, predicted = run_pass(model, test_prefix, inventory["test"], device, args.tune_batch, fine_tune=True)
        stages[stage]["test"] = test
        result = rows_for(predicted, inventory["test"])
        csv_write(out / f"{stage}_test_predictions.csv", result)
        error_grid(result, source_paths, stage, out / f"errors_{stage}.png")
        print(f"Test {stage}: accuracy={test['accuracy']:.4f}, macro F1={test['macro_f1']:.4f}, "
              f"Semi-open={test['original_class']['Semi-open']['recognition_rate']:.4f}", flush=True)
    summary = dict(best_stage=best_stage, stages=stages, cross_split_exact_duplicates=exact_duplicates)
    json_write(out / "metrics.json", summary)
    curves(history, out / "training_curves.png")
    confusion(stages, out / "test_confusion.png")
    summary_html(out / "report.html", summary)
    print(f"Completed: {out}", flush=True)


if __name__ == "__main__":
    main()
