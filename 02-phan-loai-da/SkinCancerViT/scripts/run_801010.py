"""Run from the project root with .cache/py312bench/python.exe scripts/run_801010.py."""
from pathlib import Path
import sys, os, subprocess, json, csv, time, msvcrt
root=Path(__file__).resolve().parents[1]
os.chdir(root)
os.environ.update(HF_HUB_OFFLINE='1', YOLO_AUTOINSTALL='false', MPLBACKEND='Agg', PYTHONUTF8='1')
out=root/'results/benchmark_801010'
out.mkdir(parents=True,exist_ok=True)
lock=(out/'queue.lock').open('a+b')
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
models='resnet50 efficientnet_b0 vit_b_16 convnextv2_tiny mobilenetv4_conv_small yolo26n_cls densenet121 swin_t yolo11n_cls efficientnet_v2_l legacy_efficientnet_b0 legacy_resnet50 yolov8n_cls mobilenet_v3_small'.split()
from concurrent.futures import ThreadPoolExecutor, as_completed
jobs=[(p,m) for p in (0,80) for m in models
      if m!='legacy_resnet50' and not (p==80 and m=='efficientnet_v2_l')]
jobs.append((80,'efficientnet_v2_l'))
assert len(jobs)==len(set(jobs))==26
pair={'yolov8n_cls','mobilenet_v3_small'}
def update(active):
    rows=[]
    for p,m in jobs:
        folder=out/f'freeze_{p}'/m
        paths=sorted(folder.glob(f'*/{m}/seed_42/metrics.json'))
        r=json.loads(paths[-1].read_text()) if paths else {}
        rows.append(dict(freeze_percent=p,model=m,status=r.get('status','running' if (p,m) in active else 'failed' if (p,m) in failed else 'pending'),
            **{k:r.get(k,'') for k in ('completed_epochs','best_epoch','validation_macro_f1','accuracy','balanced_accuracy','macro_f1','macro_auc_ovr')}))
    with (out/'summary.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader();w.writerows(rows)
    try: (out/'summary.tmp').replace(out/'summary.csv')
    except PermissionError: pass
    (out/'status.json').write_text(json.dumps(dict(pid=os.getpid(),active=active[0] if active else None,running=active,failed=failed,total=len(jobs),completed=sum(bool(r['completed_epochs']) for r in rows),updated=time.ctime()),indent=2))
failed=[]
def train(p,m):
    folder=out/f'freeze_{p}'/m
    if list(folder.glob(f'*/{m}/seed_42/metrics.json')): return True
    folder.mkdir(parents=True,exist_ok=True)
    batch=2 if m=='efficientnet_v2_l' else 4 if m in ('vit_b_16','swin_t','legacy_resnet50','convnextv2_tiny','densenet121') else 16
    for retry in range(5):
        attempt=1
        while True:
            run=folder/f'run_{attempt:02d}'
            ck=run/m/'seed_42'
            if not run.exists() or ((ck/'last.pt').exists() and not (ck/'failure.json').exists()): break
            attempt+=1
        if (run/'protocol.json').exists():
            batch=json.loads((run/'protocol.json').read_text())['batch_size']
        args=[sys.executable,'-u','-m','skincancer_vit.benchmark_801010','--models',m,'--split-dir','data/original_801010','--output-dir',str(run),'--epochs','30','--batch-size',str(batch),'--gradient-accumulation',str(16//batch),'--early-stop-patience','5','--early-stop-min-delta','0.002','--early-stop-min-epochs','10','--freeze-ratio',str(p/100),'--device','cuda','--save-last','--resume-existing','--skip-completed']
        with (folder/'training.log').open('a',encoding='utf8') as log:
            print(time.ctime(),args,file=log,flush=True)
            code=subprocess.call(args,stdout=log,stderr=subprocess.STDOUT)
        if code==0 and (ck/'metrics.json').is_file(): break
        error=(folder/'training.log').read_text(errors='replace')[-2500:].lower()
        if ('out of memory' in error or 'memory allocation failure' in error) and batch>2 and not (ck/'last.pt').exists():
            batch//=2
            continue
        break
    return (ck/'metrics.json').is_file()

def run_group(group):
    active=[j for j in group if not list((out/f'freeze_{j[0]}'/j[1]).glob(f'*/{j[1]}/seed_42/metrics.json'))]
    if not active: return
    update(active)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending={pool.submit(train,*j):j for j in active}
        for future in as_completed(pending):
            job=pending[future]
            if not future.result(): failed.append(job)
            active.remove(job)
            update(active)

if len(sys.argv)>1:
    import _winapi
    waiting={}
    for spec in sys.argv[1:]:
        name,pid=spec.split(':')
        assert name in pair or name=='resnet50'
        try:
            waiting[(80 if name=='resnet50' else 0,name)]=_winapi.OpenProcess(0x100000,False,int(pid))
        except OSError as e:
            if e.winerror!=87: raise
    while waiting:
        update(list(waiting))
        for job,h in list(waiting.items()):
            if _winapi.WaitForSingleObject(h,1000)==0:
                _winapi.CloseHandle(h)
                del waiting[job]

for level in (0,80):
    for job in jobs:
        if job[0]==level and job[1] not in pair and job!=(80,'efficientnet_v2_l'):
            run_group([job])
    for job in jobs:
        if job[0]==level and job[1] in pair: run_group([job])
run_group([(80,'efficientnet_v2_l')])
update([])

