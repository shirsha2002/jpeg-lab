"""Run every image under every condition, with restartable checkpoints."""
import argparse
import csv
import hashlib
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

import numpy as np
from PIL import Image, features

from study import ROOT, CACHE, OUT, MODELS, CONDITIONS, Classifiers, crop, variants, psnr, sha
from prepare import fetch

COLUMNS = ["image","condition","jpeg_bytes","psnr_db","rgb_hash"]
for key in MODELS:
    COLUMNS.extend(key + "_" + s for s in ("top1","top5","confidence","p_true"))


def encode(row):
    source = CACHE / "images" / row["image"]
    if sha(source) != row["sha256"]:
        raise ValueError(f"Image changed: {source}")
    with Image.open(source) as im:
        base = crop(im)
    a = np.asarray(base)
    batch, meta = [], []
    for key, im, size in variants(base):
        b = np.asarray(im)
        batch.append(b)
        meta.append([row["image"], key, size or "", round(psnr(a, b), 6) if size else "",
                     hashlib.blake2b(b, digest_size=16).hexdigest()])
    assert [r[1] for r in meta] == CONDITIONS
    return batch, meta


def classify(models, row, encoded):
    batch, meta = encoded
    for start in range(0, len(batch), 17):
        scores = models.predict(batch[start:start+17])
        for model in MODELS:
            probs = scores[model]
            top = np.argsort(-probs, axis=1, kind="stable")[:, :5]
            for i, ids in enumerate(top):
                meta[start+i].extend([ids[0], " ".join(map(str, ids)),
                                      float(probs[i, ids[0]]), float(probs[i, int(row["target"])])])
    return meta


class IntelGPU:
    """Static FP32 graphs for Intel Arc. Keep the same weights and normalization."""
    def __init__(self, models):
        import openvino as ov
        import torch
        self.mean, self.std = models.mean, models.std
        self.compiled = {}
        core = ov.Core()
        example = torch.zeros(17,3,224,224)
        with torch.no_grad():
            for key, net in models.models.items():
                graph = ov.convert_model(torch.export.export(net,(example,)),share_weights=False)
                self.compiled[key] = core.compile_model(graph,"GPU",
                    {"INFERENCE_PRECISION_HINT":"f32","PERFORMANCE_HINT":"LATENCY"})

    def predict(self, images):
        import torch
        x = torch.from_numpy(np.stack(images)).float()
        x = ((x/255-self.mean)/self.std).permute(0,3,1,2).contiguous().numpy()
        return {key:torch.from_numpy(net(x)[0]).softmax(dim=1).numpy()
                for key,net in self.compiled.items()}


def run(threads, smoke, gpu):
    for key in MODELS:
        fetch(key + ".safetensors")
    manifest = OUT / "manifest.csv"
    with manifest.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if smoke:
        rows = rows[::500]
    meta = {"python":platform.python_version(),"platform":platform.platform(),
            "versions":{k:version(k) for k in ("torch","torchvision","timm","numpy","pillow","safetensors")},
            "codec":features.version_codec("jpg"), "libjpeg_turbo":features.version_feature("libjpeg_turbo"),
            "threads":threads, "batch":17, "models":MODELS, "conditions":CONDITIONS,
            "manifest":sha(manifest), "code":{p:sha(ROOT / "src" / p) for p in ["study.py","experiment.py"]}}
    if gpu:
        import openvino as ov
        core = ov.Core()
        meta.update(backend="OpenVINO FP32", openvino=version("openvino"),
                    device=core.get_property("GPU","FULL_DEVICE_NAME"))
    else:
        meta.update(backend="PyTorch FP32",device="CPU")
    token = hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:12]
    temp = ROOT / "work" / (("test-" if smoke else "run-") + token)
    temp.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    models = Classifiers(threads)
    if gpu:
        models = IntelGPU(models)
    print("Models ready. Checkpoints:",temp.name, flush=True)
    files = []
    with ThreadPoolExecutor(2) as pool:
        for first in range(0, len(rows), 10):
            part = temp / f"{first:04d}.csv"
            files.append(part)
            if part.exists():
                continue
            group = rows[first:first+10]
            with part.with_suffix(".tmp").open("w", newline="", encoding="utf8") as f:
                writer = csv.writer(f)
                for row, encoded in zip(group, pool.map(encode, group)):
                    writer.writerows(classify(models, row, encoded))
            part.with_suffix(".tmp").replace(part)
            print(f"{first+len(group)}/{len(rows)} images in {time.perf_counter()-start:.1f}s", flush=True)
    dest = temp if smoke else OUT
    with (dest/"observations.csv").open("wb") as out:
        out.write((",".join(COLUMNS)+"\n").encode())
        for part in files:
            out.write(part.read_bytes())
    meta["observations_sha256"] = sha(dest/"observations.csv")
    (dest/"environment.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--threads",type=int,default=6)
    cli.add_argument("--smoke",action="store_true",help="Two inputs, writes only to work/")
    cli.add_argument("--gpu",action="store_true",help="Intel GPU via optional OpenVINO")
    args = cli.parse_args()
    run(args.threads, args.smoke, args.gpu)
