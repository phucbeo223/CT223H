from pathlib import Path
import csv, hashlib, collections, concurrent.futures
from PIL import Image
root=Path(__file__).resolve().parents[1]
raw=root/'data/archive (2)'
dest=root/'data/original_801010'
dest.mkdir(exist_ok=True)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def process(r):
    path=raw/Path(r['image_path']).parent.name/Path(r['image_path']).name
    assert path.stem==r['image_id']
    with path.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
    with Image.open(path) as im:
        pixels=im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR).tobytes()
    return dict(r,image_path=str(path),sha256=sha),pixels
meta={x['image_id']:x for x in read(raw/'HAM10000_metadata.csv')}
seen=collections.defaultdict(set)
for split,n in [('train',8020),('validation',1005),('test',990)]:
    rows=read(root/f'results/ham10000/data/{split}.csv')
    assert len(rows)==n
    new=[]
    with (dest/(split+'.rgb')).open('wb') as f, concurrent.futures.ThreadPoolExecutor(6) as pool:
        for r,pixels in pool.map(process,rows):
            assert all(r[k]==meta[r['image_id']][k] for k in ['lesion_id','dx'])
            r['rgb_index']=len(new)
            new.append(r)
            f.write(pixels)
    for k in ['image_id','lesion_id','sha256']:
        vals={r[k] for r in new}
        assert seen[k].isdisjoint(vals)
        if k=='image_id': assert len(vals)==n
        if k=='sha256': assert len(vals)==n-(2 if split=='train' else 0)
        seen[k].update(vals)
    with (dest/(split+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(new[0]));w.writeheader();w.writerows(new)
    print(split,len(new),collections.Counter(x['dx'] for x in new),flush=True)
assert len(seen['image_id'])==len(meta)==10015 and len(seen['lesion_id'])==7470
print('Verified')

