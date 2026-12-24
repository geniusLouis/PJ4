"""Verify the frozen PJ2/PJ3 inputs. Python 3.12+, standard library only."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
PJ2 = ROOT / 'previous/pj2/code/results'
PJ3 = ROOT / 'previous/pj3'
SIZES = {'food101': (3828, 672, 1500), 'imagenette': (8049, 1420, 3925)}
SPLITS = ('train', 'val', 'test')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def manifest(dataset):
    if dataset not in SIZES:
        raise ValueError(dataset)
    labels = read(DATA / f'{dataset}_labels.csv')
    classes = [r['label'] for r in labels]
    require([int(r['label_id']) for r in labels] == list(range(len(set(classes)))), 'label order')
    rows = read(DATA / f'splits/{dataset}.csv')
    return rows, classes


def check(dataset, raw):
    rows, classes = manifest(dataset)
    for name in (f'splits/{dataset}.csv', f'{dataset}_labels.csv'):
        require((DATA / name).read_bytes() == (PJ3 / 'data' / name).read_bytes(), name)
    old = read(PJ2 / f'data_audit/{dataset}_split.csv')
    require(old == read(PJ3 / f'data/{dataset}_split.csv'), 'PJ2 vs PJ3 source')
    require(len(rows) == len(old) == sum(SIZES[dataset]), 'size')
    for key in ('path', 'sample_id'):
        require(len({r[key] for r in rows}) == len(rows), f'duplicate {key}')
    require([{**r, 'split': 'train' if r['split']=='val' else r['split']} for r in rows] == old,
            'PJ2 vs PJ4 membership or order')
    require(Counter(r['split'] for r in rows) == Counter(dict(zip(SPLITS, SIZES[dataset]))), 'split size')
    for split in SPLITS:
        require({r['label'] for r in rows if r['split']==split} == set(classes), 'label coverage')
    if raw:
        for row in rows:
            p = raw / row['path']
            require(p.is_file() and p.stat().st_size > 0, f'missing file {p}')
    folder = PJ3 / 'results/reproduction'
    paired = read(folder / f'evaluation/{dataset}_paired.csv')
    test = [(r['sample_id'],r['label']) for r in rows if r['split']=='test']
    require(test == [(r['sample_id'], r['y_true']) for r in paired], 'history rows')
    for method, sub in [('hsv','color'),('sift','bovw'),('scratch',None),('transfer',None)]:
        path = (PJ2 / f'{sub}_classification/{dataset}_predictions.csv' if sub
                else folder / f'evaluation/{dataset}/{method}/predictions.csv')
        preds = read(path)
        require([(r['sample_id'],r['y_true'],r['y_pred']) for r in preds] ==
                [(r['sample_id'],r['y_true'],r[method]) for r in paired], str(path))
        summary = next(r for r in read(folder / 'comparison/summary.csv')
                       if r['dataset']==dataset and r['method']==method)
        require(sum(r[method]==r['y_true'] for r in paired)==int(summary['correct']), 'correct count')
    print(dataset, SIZES[dataset], len(classes), 'classes | split + history OK', '| files OK' if raw else '')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path)
    parser.add_argument('--weights', type=Path, help='Local directory containing PJ3 checkpoints')
    args = parser.parse_args()
    for dataset in SIZES:
        check(dataset, args.raw_root)
    known = read(DATA / 'checkpoints.csv')
    for row in known:
        record = json.loads((PJ3 / row['PJ3包内摘要路径']).read_text(encoding='utf-8'))
        require(record['checkpoint_sha256']==row['SHA256'], 'checkpoint history')
    require(len({r['SHA256'] for r in known}) == 8, 'expected eight records')
    print('Checkpoint metadata OK (8 hashes, not weights)')
    if args.weights:
        files = sorted(args.weights.rglob('*_best.pt'))
        require(files, 'No *_best.pt in requested directory')
        for p in files:
            with p.open('rb') as stream:
                digest = hashlib.file_digest(stream,'sha256').hexdigest()
            print(p, digest, next((r['来源']+' '+r['文件名'] for r in known if r['SHA256']==digest),
                                  'UNKNOWN - document provenance before use'))


if __name__ == '__main__':
    main()
