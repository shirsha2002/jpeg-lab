"""Run from JPEG-Lab/report with the JPEG Lab virtual environment.
Replay the fixed-quality branches. Verify stored hashes and detect the first
exact repeat of any previously decoded state, including cycles, through save 21.
"""
from pathlib import Path
import sys,csv,hashlib,io
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'src'))
from study import CACHE,OUT,QUALITIES,PASSES,save_once,crop
from PIL import Image
def rows(name):
    with (OUT/name).open(encoding="utf8") as f: return list(csv.DictReader(f))
stored={(r['image'],r['condition']):r['rgb_hash'] for r in rows('observations.csv')}
def digest(a):return hashlib.blake2b(a.tobytes(),digest_size=16).hexdigest()
def test(row):
    name=row['image']
    with Image.open(CACHE/'images'/name) as src: base=crop(src)
    assert digest(base)==stored[name,'base']
    results=[]
    for quality in QUALITIES:
        previous=base
        history={}
        cycle=start=None
        for step in range(1,22):
            current,_=save_once(previous,quality,2)
            key=digest(current)
            if step in PASSES: assert key==stored[name,f'q{quality}_{step}']
            if cycle is None and key in history:
                start=history[key];cycle=step-start
            history[key]=step
            if step==21:
                exact=(previous.tobytes()==current.tobytes())
                assert exact==(cycle==1)
            previous=current
        results.append([name,quality,start,cycle,int(exact)])
    return results
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool, (HERE/'pixel_replay.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['image','quality','first_recurrent_save','period','equal_20_and_21'])
        for i,r in enumerate(pool.map(test,rows('manifest.csv'))):
            w.writerows(r)
            if i%100==99:print(i+1,flush=True)

    with (HERE/'pixel_replay.csv').open() as new, (HERE/'pixel_audit.csv').open() as expected:
        assert list(csv.reader(new))==list(csv.reader(expected)), 'RGB recurrence check differs'
    print('All 5,000 sequences match the submitted audit.')
