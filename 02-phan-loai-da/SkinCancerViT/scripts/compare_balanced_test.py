from pathlib import Path
import csv
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix

root=Path(__file__).resolve().parents[1]
out=root/'results/test_balance_comparison'
base=root/'results/benchmark_70train_30frozen'
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def truth(folder,split):
    rows=read(root/'data'/folder/'splits'/f'{split}.csv')
    result={r['image_id']:r['dx'] for r in rows}
    assert len(result)==len(rows)
    return result
full=truth('2','test')
small=truth('balanced_eval','test')
val=truth('2','validation')
assert len(full)==990 and len(val)==1005 and len(small)==98
assert small.items()<=full.items() and val.keys().isdisjoint(full)
labels=sorted(set(full.values()))
ids=sorted(full)
y=np.array([labels.index(full[i]) for i in ids])
subset=np.array([i for i,k in enumerate(ids) if k in small])
assert np.all(np.bincount(y[subset])==14)
rng=np.random.default_rng(42)
groups=[np.flatnonzero(y==j) for j in range(7)]
draws=np.array([np.concatenate([rng.choice(g,14,replace=False) for g in groups]) for _ in range(1000)])
dirs={'ConvNeXt V2-Tiny':'convnextv2_tiny','EfficientNet-B0':'efficientnet_b0','MobileNetV4-Conv-Small':'mobilenetv4_conv_small','ViT-B/16':'vit_base_patch16_224','ResNet-50':'resnet50','YOLO26n-cls':'yolo26n_cls','MobileNetV3-Small':'mobilenetv3_small_100','YOLOv8n-cls':'yolov8n_cls_verified30','EfficientNetV2-L':'../efficientnet_v2_l_70train_30frozen/efficientnet_v2_l/seed_42'}
summary=[]
details=[]
matrix=[]
scores=[]
for ref in read(root/'benchmark_results_70train_30frozen.csv'):
    model=ref['Model']
    folder=base/dirs[model]
    rows=read(folder/'predictions.csv')
    byid={r['image_id']:r for r in rows}
    assert len(rows)==990 and {k:r['dx'] for k,r in byid.items()}==full
    pred=np.array([labels.index(byid[k]['predicted_dx']) for k in ids])
    prob=np.array([[float(byid[k]['prob_'+l]) for l in labels] for k in ids])
    assert np.allclose(prob.sum(1),1,atol=.001)
    epoch=ref['Best Epoch']
    hist=next(r for r in read(folder/'history.csv') if r['epoch']==epoch)
    result=dict(model=model,epoch=epoch,val_accuracy=hist.get('val_accuracy',hist.get('accuracy')),val_macro_f1=hist.get('val_macro_f1',hist.get('macro_f1','')))
    for split,ix in [('full',np.arange(990)),('balanced',subset)]:
        cm=confusion_matrix(y[ix],pred[ix],labels=range(7))
        tp=cm.diagonal()
        n=cm.sum(1)
        p=cm.sum(0)
        prec=tp/np.maximum(p,1)
        rec=tp/n
        spec=1-(p-tp)/(len(ix)-n)
        f1=2*tp/(p+n)
        auc=[roc_auc_score(y[ix]==j,prob[ix,j]) for j in range(7)]
        metrics=dict(accuracy=tp.sum()/len(ix),macro_f1=f1.mean(),balanced_accuracy=rec.mean(),macro_precision=prec.mean(),macro_specificity=spec.mean(),macro_auc=np.mean(auc))
        if split=='full':
            for key,col in [('accuracy','Accuracy'),('macro_f1','Macro-F1'),('balanced_accuracy','Recall (Macro)')]:
                assert abs(metrics[key]-float(ref[col]))<.00006,(model,key,metrics[key],ref[col])
        result.update({split+'_'+k:round(float(v),6) for k,v in metrics.items()})
        for j,l in enumerate(labels):
            details.append(dict(model=model,split=split,dx=l,n=n[j],precision=prec[j],recall=rec[j],specificity=spec[j],f1=f1[j],auc=auc[j]))
            matrix.append(dict(model=model,split=split,actual=l,**dict(zip(labels,cm[j]))))
    counts=np.eye(7,dtype=int)[pred[draws]]
    hits=(counts*np.eye(7,dtype=int)[y[draws]]).sum(1)
    score=(2*hits/(14+counts.sum(1))).mean(1)
    scores.append(score)
    result.update(sample_mean=score.mean(),sample_p05=np.quantile(score,.05),sample_p95=np.quantile(score,.95))
    summary.append(result)
    print(model,result['full_macro_f1'],result['balanced_macro_f1'],flush=True)
assert len(summary)==9
scores=np.array(scores)
for r,s in zip(summary,scores):
    r['top_or_tied_1000']=int((s==scores.max(0)).sum())
save('resampling.csv',[dict(draw=i+1,**{r['model']:scores[j,i] for j,r in enumerate(summary)}) for i in range(1000)])
summary.sort(key=lambda r:-r['full_macro_f1'])
out.mkdir(exist_ok=True)
save('comparison.csv',summary)
save('per_class.csv',details)
save('confusion_matrices.csv',matrix)
