"""Generate a self-contained results explorer. Optionally serve local inference."""
import base64
import io
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
from PIL import Image

from study import ROOT, CACHE, OUT, MODELS, CONDITIONS, QUALITIES, PASSES, Classifiers, labels, crop, chain, psnr
from analysis import table, load

PAGE = ROOT / "Explore.html"
DISPLAY = ["base"] + [f"q{q}_{p}" for q in QUALITIES for p in PASSES]


def png(im):
    buf = io.BytesIO()
    im.save(buf,format="PNG",compress_level=2)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def inputs(base):
    yield base
    for q in QUALITIES:
        for _, image, _ in chain(base, (q,), 2, PASSES):
            yield image


def build():
    manifest, y, models, *_ = load()
    # Illustrations, deliberately selected to include failures. All aggregate
    # plots use the complete declared sample regardless of these selections.
    hit = [m["hit"] for m in models.values()]
    both = (hit[0][:,0] * hit[1][:,0]).astype(bool)
    first, last = CONDITIONS.index("q95_1"), CONDITIONS.index("q95_20")
    chosen = []
    for a, b in [(0,1),(1,0)]:
        for i in np.flatnonzero(both & (hit[a][:,first]==1) & (hit[a][:,last]==0) & (hit[b][:,last]==1)):
            if y[i] not in [y[j] for j in chosen]:
                chosen.append(int(i))
                break
    last = CONDITIONS.index("q10_20")
    for i in np.flatnonzero(both & (hit[0][:,last]==0) & (hit[1][:,last]==0)):
        if y[i] not in [y[j] for j in chosen]:
            chosen.append(int(i))
            break
    for i in np.flatnonzero(both & (hit[0][:,last]==1) & (hit[1][:,last]==1)):
        if y[i] not in [y[j] for j in chosen] and (i>=500 or len(chosen)>=4):
            chosen.append(int(i))
            break
    rows = table("observations.csv")
    names = labels()
    examples = []
    for i in chosen:
        r = manifest[i]
        with Image.open(CACHE/"images"/r["image"]) as original:
            base = crop(original)
        values = {}
        for c,im in zip(DISPLAY,inputs(base)):
            obs = rows[len(CONDITIONS)*i+CONDITIONS.index(c)]
            assert obs["condition"] == c and obs["image"]==r["image"]
            values[c] = dict(img=png(im),psnr=obs["psnr_db"])
            for key in MODELS:
                values[c][key] = [names[int(obs[key+"_top1"])][1],float(obs[key+"_confidence"])]
        examples.append(dict(name=r["label"],id=r["image"],values=values))
    data = dict(examples=examples,qualities=QUALITIES,passes=PASSES,
                stats=[row for row in table("summary.csv") if row["group"] in ("All","imagenette","imagewoof")],
                ci=[r for r in table("contrasts.csv") if r["metric"]=="accuracy_change_pp"])
    html = (ROOT/"src"/"explorer.html").read_text(encoding="utf8")
    PAGE.write_text(html.replace("/*PAYLOAD*/",json.dumps(data,separators=(",",":"))),encoding="utf8")
    print("Built",PAGE.name,"with",[(x["name"],x["id"]) for x in examples])


def infer(data,models):
    with Image.open(io.BytesIO(data), formats=["PNG","JPEG","WEBP"]) as im:
        if im.width*im.height > 25_000_000 or max(im.size) > 12*min(im.size):
            raise ValueError("Image too large or too narrow.")
        base = crop(im)
    images = list(inputs(base))
    scores = models.predict([np.asarray(im) for im in images])
    names = labels()
    values = {}
    for i,(c,im) in enumerate(zip(DISPLAY,images)):
        p = psnr(base,im)
        values[c] = dict(img=png(im),psnr=p if np.isfinite(p) else "")
        for key,m in scores.items():
            idx = int(m[i].argmax())
            values[c][key] = [names[idx][1],float(m[i,idx])]
    return dict(name="Your photo",id="No ground truth supplied",values=values)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.reply("text/html; charset=utf-8",PAGE.read_bytes())

    def reply(self,mime,body):
        self.send_response(200)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Frame-Options","DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/predict" or self.headers.get("Origin")!=self.server.url:
            return self.send_error(403)
        try:
            n = int(self.headers.get("Content-Length","0"))
            if not 0 < n <= 12_000_000:
                return self.send_error(413)
            result = infer(self.rfile.read(n),self.server.models)
        except (OSError,ValueError,Image.DecompressionBombError):
            return self.send_error(400)
        self.reply("application/json",json.dumps(result).encode())


def serve():
    from prepare import fetch
    CACHE.mkdir(exist_ok=True)
    for name in ("resnet.safetensors","deit.safetensors","labels.json"):
        fetch(name)
    with HTTPServer(("127.0.0.1",0),Handler) as server:
        server.url = "http://127.0.0.1:"+str(server.server_port)
        server.models = Classifiers()
        print("Open",server.url,"in your browser. Press Ctrl+C here to stop.",flush=True)
        webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    import sys
    if "--serve" in sys.argv:
        serve()
    else:
        build()
