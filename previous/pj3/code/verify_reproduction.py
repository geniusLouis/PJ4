"""Verify a local four-checkpoint run, then pair it with PJ2 by test sample ID."""
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import math

repo = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--base", type=Path, required=True, help="Training run containing results/ and runs/")
parser.add_argument("--pj2-results", type=Path, required=True, help="PJ2 results directory")
args = parser.parse_args()
run = args.base
if not __debug__:
    raise RuntimeError("Use Python without -O to enable the integrity checks.")
ev=run/'results'/'evaluation'
def read(p):
    with p.open(encoding='utf-8',newline='') as f: return list(csv.DictReader(f))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
summary=read(ev/'summary.csv')
assert len(summary)==4
combined=[]
for ds in ['food101','imagenette']:
    official=[(r['sample_id'],r['label']) for r in read(repo/'data'/f'{ds}_split.csv') if r['split']=='test']
    outputs={}
    for method in ('scratch','transfer'):
        path=ev/ds/method
        rows=read(path/'predictions.csv')
        assert [(r['sample_id'],r['y_true']) for r in rows]==official
        assert len(set(i for i,_ in official))==len(rows)
        mat=Counter((r['y_true'],r['y_pred']) for r in rows)
        predicted=Counter(r['y_pred'] for r in rows)
        labels=Counter(r['y_true'] for r in rows)
        assert not (predicted.keys()-labels.keys())
        mt=read(path/'confusion_counts.csv')
        assert Counter(r['actual'] for r in mt)==Counter(list(labels))
        for r in mt:
            for label in labels:
                assert int(r[label])==mat[r['actual'],label]
        f1=sum(2*mat[k,k]/(labels[k]+predicted[k]) for k in labels)/len(labels)
        correct=sum(mat[k,k] for k in labels)
        rec=next(r for r in summary if r['method']==method and r['dataset']==ds)
        assert correct==int(rec['correct']) and math.isclose(float(rec['macro_f1']),f1) and math.isclose(float(rec['accuracy']),correct/len(rows))
        meta=json.loads((path/'run.json').read_text())
        assert sha(run/'runs'/f'{ds}_{method}_best.pt')==meta['checkpoint_sha256']
        assert sha(path/'predictions.csv')==meta['predictions_sha256']
        print(ds,method,correct,f1,json.loads((path/'metrics.json').read_text())['most_confused'])
        outputs[method]=[r['y_pred'] for r in rows]
    p2=args.pj2_results
    for method,mname in [('hsv','color'),('sift','bovw')]:
        r=read(p2/(mname+'_classification')/(ds+'_predictions.csv'))
        assert [(k['sample_id'],k['y_true']) for k in r]==official
        assert all(k['y_pred'] in labels for k in r)
        outputs[method]=[k['y_pred'] for k in r]
    merged=[{'sample_id':id,'y_true':y,**{k:outputs[k][j] for k in ['hsv','sift','scratch','transfer']}} for j,(id,y) in enumerate(official)]
    with (ev/f'{ds}_paired.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(merged[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(merged)
    pairs=Counter((r['scratch']==r['y_true'],r['transfer']==r['y_true']) for r in merged)
    print(ds, pairs)
    print('examples', [r for r in merged if r['scratch']!=r['y_true'] and r['transfer']==r['y_true']][:1])
    print('reverse', [r for r in merged if r['scratch']==r['y_true'] and r['transfer']!=r['y_true']][:1])
    combined+=merged
assert len(combined)==5425
print("VERIFIED",len(combined)*2)

