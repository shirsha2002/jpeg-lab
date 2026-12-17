"""Paired inference. All units of replication are source images, never saves."""
import csv
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np

from study import OUT, CONDITIONS, QUALITIES, MODELS, sha

DRAWS, SEED = 5000, 130


def table(filename):
    with (OUT / filename).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write_table(name, data):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        for row in data:
            writer.writerow({k:round(float(v),10) if isinstance(v,(float,np.floating)) else v
                             for k,v in row.items()})


def load():
    info = json.loads((OUT / "environment.json").read_text())
    if sha(OUT/"observations.csv") != info["observations_sha256"] or sha(OUT/"manifest.csv") != info["manifest"]:
        raise ValueError("Input hash mismatch")
    manifest, data = table("manifest.csv"), table("observations.csv")
    n, k = len(manifest), len(CONDITIONS)
    assert n == 1000 and len(data) == n*k
    assert len(set(x["image"] for x in manifest)) == n
    for i, row in enumerate(data):
        assert row["image"] == manifest[i//k]["image"] and row["condition"] == CONDITIONS[i%k]
    y = np.array([int(r["target"]) for r in manifest])
    assert len(np.unique(y)) == 20 and np.all(np.unique(y,return_counts=True)[1]==50)
    def matrix(name, dtype=float):
        return np.array([r[name] or "nan" for r in data],dtype=dtype).reshape(n,k)
    predictions = {}
    for key in MODELS:
        ids = np.array([r[key+"_top5"].split() for r in data],dtype=int).reshape(n,k,5)
        assert (ids>=0).all() and (ids<1000).all() and (np.diff(np.sort(ids),axis=-1)>0).all()
        p = matrix(key+"_top1",int)
        assert np.array_equal(p, ids[:,:,0])
        conf, true = matrix(key+"_confidence"), matrix(key+"_p_true")
        assert np.all((conf <= 1) & (true >= 0) & (true <= conf))
        predictions[key] = dict(pred=p, hit=(p==y[:,None]).astype(float),
                                top5=(ids==y[:,None,None]).any(-1), confidence=conf, truth=true)
    return manifest, y, predictions, matrix("psnr_db"), matrix("jpeg_bytes"), matrix("rgb_hash",str)


def summarize(manifest,y,models,psnr,size,digests):
    groups = {"All":np.ones(len(y),bool)}
    for source in ("imagenette","imagewoof"):
        groups[source] = np.array([r["dataset"]==source for r in manifest])
    for idx in np.unique(y):
        groups[manifest[np.flatnonzero(y==idx)[0]]["label"]] = y==idx
    records = []
    for group, mask in groups.items():
        for key,m in models.items():
            hit, pred = m["hit"][mask], m["pred"][mask]
            for j,c in enumerate(CONDITIONS):
                branch = c.split("_")[0]
                ref = CONDITIONS.index(branch+"_1") if branch not in ("base","mixed") else None
                records.append(dict(group=group,model=key,condition=c,n=int(mask.sum()),
                    top1_pct=100*hit[:,j].mean(), top5_pct=100*m["top5"][mask,j].mean(),
                    delta_base_pp=100*(hit[:,j]-hit[:,0]).mean(),
                    delta_first_pp=100*(hit[:,j]-hit[:,ref]).mean() if ref else "",
                    lost_base=int(np.sum(hit[:,0]>hit[:,j])), gained_base=int(np.sum(hit[:,0]<hit[:,j])),
                    flip_base_pct=100*np.mean(pred[:,0]!=pred[:,j]),
                    flip_first_pct=100*np.mean(pred[:,ref]!=pred[:,j]) if ref else "",
                    mean_p_true_pct=100*m["truth"][mask,j].mean(),
                    mean_confidence_pct=100*m["confidence"][mask,j].mean(),
                    mean_psnr_db=psnr[mask,j].mean() if j else "",
                    mean_bytes=size[mask,j].mean() if j else "",
                    identical_first_pct=100*np.mean(digests[mask,j]==digests[mask,ref]) if ref else ""))
    write_table("summary.csv", records)


def intervals(y, values):
    """Resample 50 images within each class. Reuse weights for all paired metrics."""
    rng = np.random.default_rng(SEED)
    weights = np.empty((DRAWS,len(y)),dtype=np.float64)
    for label in np.unique(y):
        mask = y == label
        n = mask.sum()
        weights[:,mask] = rng.multinomial(n, np.full(n,1/n), size=DRAWS)
    estimates = 100 * weights @ values / len(y)
    return np.quantile(estimates,[.025,.975],axis=0).T


def compare(y,models):
    def col(c):
        return CONDITIONS.index(c)
    cs = [f"q{q}" for q in QUALITIES]
    refs = [("base","first"),("first","last"),("base","last")]
    pairs = {}
    for left,right in refs:
        by_q = []
        for branch in cs:
            ids = dict(base=0,first=col(branch+"_1"),last=col(branch+"_20"))
            a,b = ids[left],ids[right]
            pairs[f"{branch}_{left}_to_{right}"] = ([a],[b])
            by_q.append((a,b))
        pairs[f"average_{left}_to_{right}"] = tuple(zip(*by_q))
    pairs.update({
        "full_first_to_last":([col("full_1")],[col("full_20")]),
        "full_minus_q50_last":([col("q50_20")],[col("full_20")]),
        "mixed_minus_q50_last":([col("q50_20")],[col("mixed_20")])})
    metrics = {}
    for name,(a,b) in pairs.items():
        change = []
        for key,m in models.items():
            d = (m["hit"][:,b]-m["hit"][:,a]).mean(axis=1)
            metrics[name,key,"accuracy_change_pp"] = d
            metrics[name,key,"label_flip_pct"] = (m["pred"][:,a]!=m["pred"][:,b]).mean(axis=1)
            metrics[name,key,"true_prob_change_pp"] = (m["truth"][:,b]-m["truth"][:,a]).mean(axis=1)
            change.append(d)
        metrics[name,"deit_minus_resnet","accuracy_change_pp"] = change[1]-change[0]
    bounds = intervals(y,np.column_stack(list(metrics.values())))
    output = [dict(contrast=k[0],model=k[1],metric=k[2],estimate=100*x.mean(),low95=lo,
                   high95=hi,n_images=len(y),draws=DRAWS,seed=SEED)
              for (k,x),(lo,hi) in zip(metrics.items(),bounds)]
    write_table("contrasts.csv",output)
    for r in output:
        if r["metric"]=="accuracy_change_pp" and r["contrast"].startswith("average"):
            print(r["contrast"],r["model"],"%.2f [%.2f, %.2f]"%(r["estimate"],r["low95"],r["high95"]))


if __name__ == "__main__":
    study = load()
    summarize(*study)
    compare(study[1],study[2])
