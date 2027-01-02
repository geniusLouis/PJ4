"""Fit on validation only, then evaluate a saved decision rule."""
import argparse
import csv
import json

import numpy as np

from check_project import ROOT, SIZES, read, require
from handoff import expected, load, save

OUT = ROOT / 'results/06'
ART = ROOT / 'artifacts'
LOCK = OUT / 'selection.json'


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def history():
    old = ROOT / 'previous/pj3/results/reproduction/evaluation'
    summary = read(old.parent / 'comparison/summary.csv')
    audit = []
    for ds in SIZES:
        ids, truth, _ = expected(ds, 'test')
        rows = read(old / f'{ds}_paired.csv')
        require([(r['sample_id'], r['y_true']) for r in rows] == list(zip(ids, truth)), ds)
        for method in ('hsv', 'sift', 'scratch', 'transfer'):
            count = sum(r[method] == r['y_true'] for r in rows)
            ref = next(r for r in summary if r['dataset'] == ds and r['method'] == method)
            require(count == int(ref['correct']), method)
            audit.append(dict(dataset=ds, method=method, correct=count, n=len(rows)))
    return audit


def metrics(y, pred, k):
    matrix = np.bincount(y * k + pred, minlength=k*k).reshape(k, k)
    f1 = 2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))
    return matrix, f1


def branches(ds, split):
    return [load(ART / ds / split / f'{m}_logits.npz', ds, split, 'logits')
            for m in ('scratch', 'transfer')]


def softmax(x, temperature):
    z = x.astype(float) / temperature
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def combine(pair, config):
    a, b = [softmax(x, t) for x, t in zip(pair, config['temperatures'])]
    w = config['scratch_weight']
    return (w*a + (1-w)*b).astype(np.float32)


def fit(ds):
    _, labels, names = expected(ds, 'val')
    y = np.array([names.index(v) for v in labels])
    pair = branches(ds, 'val')

    def nll(p):
        return float(-np.log(p[np.arange(len(y)), y].clip(1e-300)).mean())

    grid = [i/20 for i in range(5, 101)]
    temps = [min(grid, key=lambda t: nll(softmax(x, t))) for x in pair]
    rows = []
    # Endpoints are reported separately. Prefer raw and equal weights on ties.
    for mode, ts in [('raw', [1, 1]), ('scaled', temps)]:
        for i in sorted(range(1, 20), key=lambda i: abs(i-10)):
            config = dict(temperatures=ts, scratch_weight=i/20)
            p = combine(pair, config)
            pred = p.argmax(1)
            rows.append(dict(dataset=ds, mode=mode, scratch_T=ts[0], transfer_T=ts[1],
                             scratch_weight=i/20, accuracy=float((pred == y).mean()),
                             macro_f1=float(metrics(y, pred, len(names))[1].mean()),
                             nll=nll(p.astype(float))))
    best = max(rows, key=lambda r: r['macro_f1'])
    return dict(temperatures=[best['scratch_T'], best['transfer_T']],
                scratch_weight=best['scratch_weight'], mode=best['mode'],
                fitted_temperatures=temps), rows


def export(ds, split, config):
    p = combine(branches(ds, split), config)
    save(ART / ds / split / 'ensemble_scores.npz', ds, split,
         *expected(ds, split), p, 'probability')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['history', 'val', 'test'])
    stage = parser.parse_args().stage
    if stage == 'history':
        write('history.csv', history())
    elif stage == 'val':
        configs, search = {}, []
        for dataset in SIZES:
            configs[dataset], rows = fit(dataset)
            search.extend(rows)
            export(dataset, stage, configs[dataset])
        write('search.csv', search)
        LOCK.write_text(json.dumps(configs, indent=2) + '\n', encoding='utf-8')
    else:
        for dataset, config in json.loads(LOCK.read_text()).items():
            export(dataset, stage, config)
