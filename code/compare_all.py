"""Recompute chapter 6 tables and original-image panels from locked exports."""
import hashlib
import json
from timeit import repeat

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from check_project import ROOT, SIZES, manifest, read, require
from ensemble import ART, LOCK, OUT, branches, combine, metrics, write
from handoff import expected, load


def paired(y, base, target):
    delta = (target == y).astype(int) - (base == y)
    fixed, lost = int(sum(delta == 1)), int(sum(delta == -1))
    require(fixed-lost == int(sum(target == y)-sum(base == y)), 'net')
    rng = np.random.default_rng(42)
    draws = np.concatenate([rng.choice(delta, (100, len(y))).mean(1) for _ in range(20)])
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(fixed=fixed, lost=lost, net=fixed-lost, delta=delta.mean(), low=lo, high=hi)


def panel(ds, ids, y, names, preds):
    paths = {r['sample_id']: r['path'] for r in manifest(ds)[0]}
    base, target = preds['transfer'] == y, preds['ensemble'] == y
    canvas = Image.new('RGB', (1500, 525), 'white')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=21)
    rows = []
    for col, (title, mask) in enumerate([('Correction', ~base & target),
                                         ('Regression', base & ~target),
                                         ('Both wrong', ~base & ~target)]):
        x = col*500 + 16
        draw.text((x, 6), f'{title}  (n={mask.sum()})', fill='#143454', font=font)
        if not mask.any():
            draw.text((x, 130), 'No matching image', fill='black', font=font)
            continue
        i = min(np.flatnonzero(mask), key=ids.__getitem__)
        with Image.open(ROOT / 'data/raw' / paths[ids[i]]) as im:
            pic = ImageOps.contain(im.convert('RGB'), (470, 286))
            canvas.paste(pic, (x+(470-pic.width)//2, 38+(286-pic.height)//2))
        row = dict(dataset=ds, group=title, sample_id=ids[i], truth=names[y[i]])
        row.update({m: names[preds[m][i]] for m in ('scratch', 'transfer', 'deep', 'ensemble')})
        rows.append(row)
        lines = [ids[i]] + [f'{k}   {v}' for k, v in list(row.items())[3:]]
        for j, line in enumerate(lines):
            draw.text((x, 332+j*31), line, font=font, fill='black')
    canvas.save(OUT / f'{ds}.jpg', quality=92)
    return rows


def evaluate(ds, split, tables):
    ids, labels, names = expected(ds, split)
    k = len(names)
    y = np.array([names.index(v) for v in labels])
    folder = ART / ds / split
    config = json.loads(LOCK.read_text())[ds]
    pair = branches(ds, split)
    preds = {}
    for chapter, method in [('01', 'hsv'), ('01', 'bovw'), ('02', 'early')]:
        rows = read(ROOT / 'results' / chapter / ds / split / f'{method}_predictions.csv')
        require([(r['sample_id'], r['y_true']) for r in rows] == list(zip(ids, labels)), method)
        preds[method] = np.array([names.index(r['y_pred']) for r in rows])
    for method, kind in [('late', 'margin'), ('multilevel', 'logits'), ('deep', 'logits'),
                         ('ensemble', 'probability')]:
        scores = load(folder / f'{method}_scores.npz', ds, split, kind)
        preds[method] = scores.argmax(1)
    require(np.array_equal(scores, combine(pair, config)), 'stale probability export')
    preds['scratch'], preds['transfer'] = [x.argmax(1) for x in pair]
    for mode, ts in [('raw', [1, 1]), ('scaled', config['fitted_temperatures'])]:
        search = [r for r in read(OUT / 'search.csv') if r['dataset'] == ds and r['mode'] == mode]
        w = float(max(search, key=lambda r: float(r['macro_f1']))['scratch_weight'])
        for tag, weight in [('equal', .5), ('weighted', w)]:
            preds[f'{mode}_{tag}'] = combine(pair, dict(temperatures=ts, scratch_weight=weight)).argmax(1)

    for file in ['scratch_logits', 'transfer_logits', 'deep_scores', 'multilevel_scores',
                 'late_scores', 'ensemble_scores']:
        path = folder / (file + '.npz')
        tables['files'].append(dict(path=path.relative_to(ROOT).as_posix(), rows=len(y), cols=k,
                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for r in read(ROOT / f'results/03/{split}_metrics.csv'):
        if r['dataset'] == ds:
            require(sum(preds[r['method']] == y) == int(r['correct']), r['method'])
    # Time only the in-memory decision step. Source classifier timings are separate.
    elapsed = np.median(repeat(lambda: combine(pair, config), number=20, repeat=5))/20
    params = dict(hsv=1025*k, bovw=257*k, early=1281*k, late=1282*k,
                  transfer=513*k, scratch=513*k, multilevel=198144+257*k, deep=262400+257*k)
    src = {}
    for chapter in ('01', '02', '04'):
        for r in read(ROOT / f'results/{chapter}/{split}_metrics.csv'):
            if r['dataset'] == ds:
                src[r['method']] = r
    for m, p in preds.items():
        matrix, f1 = metrics(y, p, k)
        key = dict(dataset=ds, split=split, method=m)
        ref = src.get('equal_proj' if m == 'multilevel' else m, {})
        seconds = ref.get('predict_seconds', ref.get('infer_seconds', ''))
        if m == 'deep':
            # PR 5, weighted head, seed 42. Convert batch milliseconds to seconds.
            ms = {'food101': (1.4802, 4.4888), 'imagenette': (4.145, 12.8894)}
            seconds = ms[ds][int(split == 'test')]/1000
        if m == 'ensemble':
            seconds = elapsed
        tables['overall'].append(dict(**key, n=len(y), correct=int((p == y).sum()),
                                      accuracy=(p == y).mean(), macro_f1=f1.mean(),
                                      head_params=params.get(m, 1026*k), seconds=seconds))
        for j, name in enumerate(names):
            tables['per_class'].append(dict(**key, label=name, support=int(sum(y == j)), f1=f1[j]))
            tables['confusion'].append(dict(**key, truth=name, counts=json.dumps(matrix[j].tolist())))
    if split == 'test':
        for m in preds:
            if m != 'ensemble':
                tables['paired'].append(dict(dataset=ds, baseline=m, target='ensemble',
                                             **paired(y, preds[m], preds['ensemble'])))
        tables['cases'].extend(panel(ds, ids, y, names, preds))
    write(f'{ds}_{split}_predictions.csv',
          [dict(sample_id=sid, y_true=labels[i], y_pred=names[preds['ensemble'][i]])
           for i, sid in enumerate(ids)])


if __name__ == '__main__':
    tables = {name: [] for name in ['overall', 'per_class', 'confusion', 'paired', 'files', 'cases']}
    for dataset in SIZES:
        for partition in ['val', 'test']:
            evaluate(dataset, partition, tables)
    for name, rows in tables.items():
        write(name + '.csv', rows)
