"""Integrity, codec and numerical checks. CPU replay writes only verification data."""
import argparse
import csv
import io
import json
import hashlib

import numpy as np
from PIL import Image

from study import CACHE, OUT, MODELS, CONDITIONS, Classifiers, crop, chain, psnr, save_once, sha
from experiment import encode, classify, COLUMNS
from analysis import table, load, write_table


def codec_checks():
    rng = np.random.default_rng(130)
    a = Image.fromarray(rng.integers(0,256,(224,224,3), dtype=np.uint8))
    stages = list(chain(a,(50,),2,(1,2,20)))
    one, _ = save_once(a,50,2)
    two, _ = save_once(one,50,2)
    assert np.array_equal(one,stages[0][1]) and np.array_equal(two,stages[1][1])
    assert not np.array_equal(one,two)
    assert np.isinf(psnr(a,a)) and 0 < psnr(a,two) < 60
    assert np.array_equal(list(chain(a,(90,50),2,(2,)))[0][1],
                          save_once(save_once(a,90,2)[0],50,2)[0])
    png = a
    for _ in range(20):
        data = io.BytesIO()
        png.save(data,"PNG")
        png = Image.open(data).convert("RGB")
    assert np.array_equal(a,png)
    print("Passed iterative JPEG, alternating quality and lossless PNG checks.")


def replay():
    manifest = table("manifest.csv")
    cpu = Classifiers(4)
    rows = []
    for example in manifest[::50]:
        rows.extend(classify(cpu, example, encode(example)))
    assert len(rows)==20*len(CONDITIONS)
    with (OUT/"cpu_replay.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    print("Replayed the first image of each class on CPU.")


def verify():
    manifest,y,models,psnr_values,size,digests=load()
    assert all(sha(CACHE/"images"/x["image"])==x["sha256"] for x in manifest)
    assert np.all(np.isfinite(psnr_values[:,1:])) and np.all(size[:,1:]>0)
    assert np.all(digests[:,0:1]!=digests[:,1:])
    primary = {(r["image"],r["condition"]):r for r in table("observations.csv")}
    comparison = table("cpu_replay.csv")
    expected = {(r["image"],c) for r in manifest[::50] for c in CONDITIONS}
    assert {(r["image"],r["condition"]) for r in comparison} == expected
    assert len(comparison)==len(expected)
    diffs=[]
    for key in MODELS:
        errors,disagreements=[],0
        for r in comparison:
            a = primary[r["image"],r["condition"]]
            assert a["rgb_hash"] == r["rgb_hash"] and a["jpeg_bytes"] == r["jpeg_bytes"]
            disagreements += int(a[key+"_top1"]!=r[key+"_top1"])
            errors.append(abs(float(a[key+"_confidence"])-float(r[key+"_confidence"])))
        diffs.append(dict(model=key,n=len(errors),different_top1=disagreements,
                          max_abs_confidence_error=max(errors),mean_abs_confidence_error=np.mean(errors)))
        assert max(errors)<.001 and disagreements<=1
    write_table("replay_check.csv",diffs)
    summary=table("summary.csv")
    assert len(summary)==23*len(MODELS)*len(CONDITIONS)
    for r in summary:
        assert float(r["top5_pct"])>=float(r["top1_pct"])
        assert np.isclose(float(r["delta_base_pp"]),100*(int(r["gained_base"])-int(r["lost_base"]))/int(r["n"]))
    for key in MODELS:
        for c in CONDITIONS:
            j = CONDITIONS.index(c)
            acc=100*np.mean([int(primary[r["image"],c][key+"_top1"])==int(r["target"]) for r in manifest])
            s = next(r for r in summary if r["group"]=="All" and r["condition"]==c and r["model"]==key)
            assert np.isclose(acc,float(s["top1_pct"]))
    for row in table("contrasts.csv"):
        assert float(row["low95"])<=float(row["high95"])
    print("All integrity checks passed.",diffs)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--replay",action="store_true")
    cli.add_argument("--only-replay",action="store_true")
    args=cli.parse_args()
    codec_checks()
    if args.replay or args.only_replay:
        replay()
    if not args.only_replay:
        verify()
