"""Fetch verified resources and select original ImageNet validation IDs only."""
import csv
import re
import tarfile
import urllib.request
import shutil
import hashlib
from pathlib import PurePosixPath
from collections import Counter

from study import CACHE, MODELS, OUT, labels, sha

FILES = {
    "labels.json": ("https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json",
                    "a1e7a966a1f601d39e4b43e119b3e7dd4a2ad3ea08cf69847cbaf021013767bc"),
    "resnet.safetensors": (f"https://huggingface.co/timm/{MODELS['resnet']}/resolve/491b427b45c94c7fb0e78b5474cc919aff584bbf/model.safetensors",
                           "80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612"),
    "deit.safetensors": (f"https://huggingface.co/timm/{MODELS['deit']}/resolve/80e968688553f219e4a86f940ed945a23709c16f/model.safetensors",
                         "21d4764d94f6c3ffdb6da3581115a0a1ee2d505537d96883b540e54766407c9e")
}
DATASETS = {"imagenette":"569b4497c98db6dd29f335d1f109cf315fe127053cedf69010d047f0188e158c","imagewoof":"7db6120fdb9ae079e26346f89e7b00d7f184f8137791609b97fd0405d3f92305"}
for name, digest in DATASETS.items():
    filename = name + "2-320.tgz"
    FILES[filename] = ("https://s3.amazonaws.com/fast-ai-imageclas/" + filename, digest)


def fetch(name):
    url, expected = FILES[name]
    path = CACHE / name
    if path.exists() and sha(path) == expected:
        return path
    print("Downloading", name, flush=True)
    temp = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=600) as response, temp.open("wb") as f:
        shutil.copyfileobj(response, f)
    if sha(temp) != expected:
        raise ValueError(f"Unexpected checksum for {name}, check the source before using it.")
    temp.replace(path)
    return path


def prepare():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    images = CACHE / "images"
    images.mkdir(exist_ok=True)
    for name in FILES:
        fetch(name)
    classes = {s: (i, name) for i, (s, name) in enumerate(labels())}
    with (OUT / "class_index.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "synset", "label"])
        writer.writerows((idx, synset, label) for synset,(idx,label) in classes.items())
    rows = []
    for dataset in DATASETS:
        with tarfile.open(CACHE / (dataset + "2-320.tgz"), "r|gz") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if not member.isfile() or not re.fullmatch(r"ILSVRC2012_val_\d{8}\.JPEG", path.name):
                    continue
                synset = path.parent.name
                idx, label = classes[synset]
                data = archive.extractfile(member).read()
                (images / path.name).write_bytes(data)
                rows.append((dataset, idx, label, path.name, synset, member.name,
                             hashlib.sha256(data).hexdigest()))
    counts = Counter(r[1] for r in rows)
    if len(counts) != 20 or set(counts.values()) != {50} or len({r[3] for r in rows}) != 1000:
        raise ValueError(f"Unexpected validation sample: {counts}")
    with (OUT / "manifest.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset","target","label","image","synset","archive_path","sha256"])
        writer.writerows(sorted(rows))
    print("Verified", len(rows), "original validation images in", len(counts), "classes.")


if __name__ == "__main__":
    prepare()

