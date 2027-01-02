"""Read-only checks of the chapter 6 submission."""
import hashlib
import json
from zipfile import ZipFile
from xml.etree import ElementTree

import numpy as np

from check_project import ROOT, SIZES, read, require
from ensemble import LOCK, OUT, branches, combine, fit, history
from compare_all import paired
from handoff import expected, load


def verify():
    require([{k: str(v) for k, v in r.items()} for r in history()] ==
            read(OUT / 'history.csv'), 'history')
    files = read(OUT / 'files.csv')
    require(len({r['path'] for r in files}) == 24, 'files')
    for r in files:
        path = ROOT / r['path']
        require(hashlib.sha256(path.read_bytes()).hexdigest() == r['sha256'], str(path))
    configs = json.loads(LOCK.read_text())
    for ds in SIZES:
        config, search = fit(ds)
        require(config == configs[ds], ds)
        require([{k: str(v) for k, v in r.items()} for r in search] ==
                [r for r in read(OUT / 'search.csv') if r['dataset'] == ds], 'search')
        for split in ['val', 'test']:
            ids, labels, names = expected(ds, split)
            y = np.array([names.index(v) for v in labels])
            pair = branches(ds, split)
            folder = ROOT / 'artifacts' / ds / split
            p = load(folder / 'ensemble_scores.npz', ds, split, 'probability')
            require(np.array_equal(p, combine(pair, config)), 'probabilities')
            pred = p.argmax(1)
            rows = read(OUT / f'{ds}_{split}_predictions.csv')
            require([(r['sample_id'], r['y_true'], r['y_pred']) for r in rows] ==
                    list(zip(ids, labels, np.array(names)[pred])), 'predictions')
            f1 = [2*np.sum((y == j) & (pred == j))/(sum(y == j)+sum(pred == j))
                  for j in range(len(names))]
            def selected(name):
                return [r for r in read(OUT / name) if r['dataset'] == ds
                        and r['split'] == split and r['method'] == 'ensemble']
            row, = selected('overall.csv')
            require(int(row['correct']) == sum(pred == y) and
                    np.isclose(float(row['accuracy']), (pred == y).mean()) and
                    np.isclose(float(row['macro_f1']), np.mean(f1)), 'overall')
            require(np.allclose(f1, [float(r['f1']) for r in selected('per_class.csv')]), 'F1')
            if split == 'test':
                for method in ['transfer', 'multilevel', 'deep']:
                    scores = pair[1] if method == 'transfer' else load(
                        folder / f'{method}_scores.npz', ds, split, 'logits')
                    stats = paired(y, scores.argmax(1), pred)
                    ref, = [r for r in read(OUT / 'paired.csv')
                            if r['dataset'] == ds and r['baseline'] == method]
                    require(all(np.isclose(float(ref[k]), v) for k, v in stats.items()), method)
            print(ds, split, row['correct'], '/', len(y), 'OK')
    with ZipFile(ROOT / 'report/chapters/06.docx') as doc:
        xml = ElementTree.fromstring(doc.read('word/document.xml'))
        require(len(xml.findall('.//{*}tbl')) == 8 and len(xml.findall('.//{*}drawing')) == 2
                and sum(not e.attrib for e in xml.findall(".//{*}pageBreakBefore")) == 5, 'report')
        for ds in SIZES:
            require((OUT / f'{ds}.jpg').read_bytes() in
                    [doc.read(n) for n in doc.namelist() if n.startswith('word/media/')], ds)


if __name__ == '__main__':
    verify()
