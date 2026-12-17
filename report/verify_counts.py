"""Recalculate the additional counts in Tables 6 and 7 from JPEG-Lab/report.
Use the project environment and run src/prepare.py once to cache the benchmark.
Run pixel_audit.py first to regenerate pixel_audit.csv for comparison.
"""
import csv,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'src'))
from study import CACHE,OUT,QUALITIES,PASSES,crop,chain
from PIL import Image
import numpy as np
def read(f):
    with f.open(encoding='utf8') as src:return list(csv.DictReader(src))
r=read(HERE/'pixel_audit.csv')
assert len(r)==5000
for q in QUALITIES:
    subset=[s for s in r if int(s['quality'])==q]
    print('Unchanged on next save at Q',q,[sum(x['period']=='1' and int(x['first_recurrent_save'])<=t for x in subset) for t in PASSES])
for row in r:
    if row['period']!='2': continue
    with Image.open(CACHE/'images'/row['image']) as im: base=crop(im)
    a,b,c=[np.array(x) for k,x,_ in chain(base,(int(row['quality']),),2,[20,21,22])]
    assert np.array_equal(a,c) and not np.array_equal(a,b)
    print(row['image'],'alternating RGB channels',np.count_nonzero(a!=b))
obs={(s["image"],s["condition"]):s for s in read(OUT/'observations.csv')}
manifest=read(OUT/'manifest.csv')
targets=np.array([int(s['target']) for s in manifest])
for q in QUALITIES:
    lists=[]
    for model in ['resnet','deit']:
        a,b=np.array([[int(obs[r['image'],f'q{q}_{p}'][model+'_top1']) for r in manifest] for p in [1,20]])
        lists.append(a!=b)
        print(q,model,'lost, gained, other, total',((a==targets)&(b!=targets)).sum(),((a!=targets)&(b==targets)).sum(),((a!=targets)&(b!=targets)&(a!=b)).sum(),(a!=b).sum())
    print('both models changed',np.count_nonzero(lists[0]&lists[1]))
