"""Run from the project root with .cache/py312bench/python.exe scripts/run_350.py."""
from pathlib import Path
import sys, os, subprocess, json, csv, time, msvcrt
root=Path(__file__).resolve().parents[1]
os.chdir(root)
os.environ.update(HF_HUB_OFFLINE='1', YOLO_AUTOINSTALL='false', MPLBACKEND='Agg', PYTHONUTF8='1')
out=root/'results/benchmark_350'
out.mkdir(parents=True,exist_ok=True)
lock=(out/'queue.lock').open('a+b')
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
models='resnet50 efficientnet_b0 vit_b_16 convnextv2_tiny mobilenetv4_conv_small yolo26n_cls densenet121 swin_t yolo11n_cls efficientnet_v2_l legacy_efficientnet_b0 legacy_resnet50 yolov8n_cls mobilenet_v3_small'.split()
jobs=[(p,m) for p in (0,90,50) for m in models]
def update(active):
    rows=[]
    for p,m in jobs:
        folder=out/f'freeze_{p}'/m
        paths=sorted(folder.glob(f'*/{m}/seed_42/metrics.json'))
        r=json.loads(paths[-1].read_text()) if paths else {}
        rows.append(dict(freeze_percent=p,model=m,status=r.get('status','running' if active==(p,m) else 'failed' if (p,m) in failed else 'pending'),
            **{k:r.get(k,'') for k in ('completed_epochs','best_epoch','validation_macro_f1','accuracy','balanced_accuracy','macro_f1','macro_auc_ovr')}))
    with (out/'summary.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader();w.writerows(rows)
    try: (out/'summary.tmp').replace(out/'summary.csv')
    except PermissionError: pass
    (out/'status.json').write_text(json.dumps(dict(pid=os.getpid(),active=active,failed=failed,total=len(jobs),completed=sum(bool(r['completed_epochs']) for r in rows),updated=time.ctime()),indent=2))
failed=[]
# Allow a replacement queue to wait for an existing training worker.
if len(sys.argv)==3 and sys.argv[1]=='--wait-vit':
    import _winapi
    handle=_winapi.OpenProcess(0x100000,False,int(sys.argv[2]))
    update((0,'vit_b_16'))
    _winapi.WaitForSingleObject(handle,0xffffffff)
    _winapi.CloseHandle(handle)
for p,m in jobs:
    folder=out/f'freeze_{p}'/m
    if list(folder.glob(f'*/{m}/seed_42/metrics.json')): continue
    folder.mkdir(parents=True,exist_ok=True)
    update((p,m))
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
        args=[sys.executable,'-u','-m','skincancer_vit.benchmark_350','--models',m,'--split-dir','data/split_350/balanced_train/splits','--output-dir',str(run),'--epochs','30','--batch-size',str(batch),'--gradient-accumulation',str(16//batch),'--early-stop-patience','5','--early-stop-min-delta','0.002','--early-stop-min-epochs','10','--freeze-ratio',str(p/100),'--device','cuda','--save-last','--resume-existing','--skip-completed']
        with (folder/'training.log').open('a',encoding='utf8') as log:
            print(time.ctime(),args,file=log,flush=True)
            code=subprocess.call(args,stdout=log,stderr=subprocess.STDOUT)
        if code==0 and (ck/'metrics.json').is_file(): break
        error=(folder/'training.log').read_text(errors='replace')[-2500:].lower()
        if 'out of memory' in error and batch>1 and (ck/'failure.json').exists():
            batch//=2
            continue
        break
    if not (ck/'metrics.json').is_file(): failed.append((p,m))
    update(None)

