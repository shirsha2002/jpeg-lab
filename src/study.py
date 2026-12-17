"""Inference and codec primitives shared by the benchmark and live demo."""
import io
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
OUT = ROOT / "results"
MODELS = {"resnet": "resnet18.a1_in1k", "deit": "deit_tiny_patch16_224.fb_in1k"}
QUALITIES = (95, 75, 50, 25, 10)
PASSES = (1, 2, 5, 10, 20)
# Each input has independent branches. Only even checkpoints in the alternating
# sequence end at Q50, so compare them to fixed Q50 at the same save count.
BRANCHES = [(f"q{q}", (q,), 2, PASSES) for q in QUALITIES] + [
    ("full", (50,), 0, PASSES),
    ("mixed", (90, 50), 2, (2, 10, 20)),
]
CONDITIONS = ["base"] + [f"{k}_{p}" for k, _, _, steps in BRANCHES for p in steps]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def labels():
    raw = json.loads((CACHE / "labels.json").read_text())
    assert len(raw) == 1000
    return [(raw[str(i)][0], raw[str(i)][1].replace("_", " ")) for i in range(1000)]


def crop(image):
    """Shared preprocessing before JPEG. No model-specific resizing afterwards."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = image.size
    image = image.resize((round(w * 256 / min(w,h)), round(h * 256 / min(w,h))),
                         Image.Resampling.BICUBIC)
    x, y = [(n - 224) // 2 for n in image.size]
    return image.crop((x, y, x + 224, y + 224))


def save_once(image, q, subsampling):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=q, subsampling=subsampling,
               optimize=False, progressive=False)
    size = buf.tell()
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB"), size


def chain(base, qualities, sub, steps):
    current = base
    for i in range(1, max(steps) + 1):
        current, size = save_once(current, qualities[(i-1) % len(qualities)], sub)
        if i in steps:
            yield i, current, size


def variants(base):
    yield "base", base, 0
    for k, qualities, sub, steps in BRANCHES:
        for p, current, size in chain(base, qualities, sub, steps):
            yield f"{k}_{p}", current, size


def psnr(a, b):
    mse = np.mean(np.square(np.asarray(a, dtype=np.float32) - np.asarray(b)), dtype=np.float64)
    return float(10 * np.log10(255**2 / mse)) if mse else float("inf")


class Classifiers:
    def __init__(self, threads=6):
        import torch
        torch.set_num_threads(threads)
        import timm
        from safetensors.torch import load_file
        self.models = {}
        for key, name in MODELS.items():
            m = timm.create_model(name, pretrained=False)
            m.load_state_dict(load_file(str(CACHE / f"{key}.safetensors")), strict=True)
            self.models[key] = m.eval().to(memory_format=torch.channels_last)
        self.mean = torch.tensor([.485, .456, .406])
        self.std = torch.tensor([.229, .224, .225])

    def predict(self, images):
        import torch
        with torch.inference_mode():
            x = torch.from_numpy(np.stack(images)).float()
            x = ((x / 255 - self.mean) / self.std).permute(0, 3, 1, 2)
            return {key: m(x).softmax(dim=1).numpy() for key, m in self.models.items()}
