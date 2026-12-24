"""Dataset, letterboxing, and official DINOv3 model for the RGB experiment."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "DeepDoors2-RGB"
WEIGHTS = ROOT / "weights" / "dinov3-convnext-tiny"
PRETRAINED_SHA256 = "bd30a9459d6149564ef53af6e8a1999980953b009b94cde836ac1bac4d339cb2"
WIDTH, HEIGHT = 512, 288
LABELS = ("Closed", "Open")
ORIGINAL = {"Closed": "Closed", "Open": "Open", "Semi": "Semi-open"}
EXPECTED = {"train": 800, "val": 100, "test": 100}
FILENAME = re.compile(r"Door\d{4}(?:\.(?:png|jpe?g))?", re.I)


@dataclass(frozen=True)
class Sample:
    split: str
    source_class: str
    path: Path
    digest: str

    @property
    def label(self):
        return int(self.source_class != "Closed")

    @property
    def original_name(self):
        return ORIGINAL[self.source_class]


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def audit_rgb():
    inventory = {}
    same_bytes = defaultdict(set)
    for split, expected in EXPECTED.items():
        items = []
        for source_class in ORIGINAL:
            directory = DATA / split / source_class
            if not directory.is_dir():
                raise ValueError(f"Official directory missing: {directory}")
            paths = sorted(p for p in directory.iterdir() if p.is_file() and FILENAME.fullmatch(p.name))
            if len(paths) != expected:
                raise ValueError(f"{directory}: found {len(paths)} images, expected {expected}")
            for path in paths:
                with Image.open(path) as image:
                    if image.format not in ("PNG", "JPEG"):
                        raise ValueError(f"Unexpected image format: {path}")
                    image.verify()
                identity = digest(path)
                same_bytes[identity].add(split)
                items.append(Sample(split, source_class, path, identity))
        inventory[split] = items
    overlap = Counter(tuple(sorted(splits)) for splits in same_bytes.values() if len(splits) > 1)
    return inventory, {" + ".join(splits): count for splits, count in sorted(overlap.items())}


class Letterbox:
    def __init__(self):
        config = json.loads((WEIGHTS / "preprocessor_config.json").read_text())
        self.mean = torch.tensor(config["image_mean"], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(config["image_std"], dtype=torch.float32).view(3, 1, 1)
        self.pad = tuple(round(value * 255) for value in config["image_mean"])

    def canvas(self, file):
        with Image.open(file) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        ratio = min(WIDTH / image.width, HEIGHT / image.height)
        scaled = image.resize((max(1, round(image.width * ratio)), max(1, round(image.height * ratio))),
                              Image.Resampling.BICUBIC)
        result = Image.new("RGB", (WIDTH, HEIGHT), self.pad)
        result.paste(scaled, ((WIDTH - scaled.width) // 2, (HEIGHT - scaled.height) // 2))
        return result

    def __call__(self, file):
        pixels = torch.from_numpy(np.array(self.canvas(file), dtype=np.uint8)).permute(2, 0, 1)
        return ((pixels.float() / 255.0) - self.mean) / self.std


class DoorImages(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.transform(self.samples[index].path)


class DoorClassifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.config.hidden_sizes[-1], 2)

    @property
    def stage4(self):
        return self.backbone.model.stages[-1]

    def configure(self, fine_tune):
        self.backbone.requires_grad_(False)
        if fine_tune:
            self.stage4.requires_grad_(True)
        self.head.requires_grad_(True)

    def train_phase(self, training, fine_tune):
        self.backbone.eval()
        self.stage4.train(training and fine_tune)
        self.head.train(training)

    def prefix(self, images):
        for stage in self.backbone.model.stages[:-1]:
            images = stage(images)
        return images

    def embed(self, prefix):
        features = self.stage4(prefix)
        pooled = self.backbone.pool(features).flatten(1)
        return self.backbone.layer_norm(pooled)

    def classify(self, features, fine_tune):
        embedding = self.embed(features) if fine_tune else features
        return self.head(embedding.float())

    def forward(self, images):
        embedding = self.backbone(pixel_values=images).pooler_output
        return self.head(embedding.float())

    @classmethod
    def pretrained(cls):
        actual = digest(WEIGHTS / "model.safetensors")
        if actual != PRETRAINED_SHA256:
            raise ValueError("DINOv3 checkpoint SHA-256 differs from Meta's original distribution")
        backbone, loading = DINOv3ConvNextModel.from_pretrained(
            str(WEIGHTS), local_files_only=True, use_safetensors=True, output_loading_info=True
        )
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if loading.get(key):
                raise ValueError(f"{key}: {loading[key]}")
        if tuple(backbone.config.hidden_sizes) != (96, 192, 384, 768) or tuple(backbone.config.depths) != (3, 3, 9, 3):
            raise ValueError("The source checkpoint is not the ConvNeXt-Tiny architecture")
        return cls(backbone)

    @classmethod
    def from_saved(cls, checkpoint, device="cpu"):
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        network = cls(DINOv3ConvNextModel(DINOv3ConvNextConfig.from_dict(data["backbone_config"])))
        network.load_state_dict(data["state_dict"])
        return network.to(device).eval(), data
