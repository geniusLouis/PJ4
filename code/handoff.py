"""Read and write split-specific project matrices in canonical sample and class order."""
from pathlib import Path
import argparse
import numpy as np
from check_project import manifest, require, SIZES, SPLITS

KINDS = ('feature', 'margin', 'logits', 'probability')


def expected(dataset, split):
    require(split in SPLITS, 'unknown split')
    rows, classes = manifest(dataset)
    rows = [r for r in rows if r['split'] == split]
    return [r['sample_id'] for r in rows], [r['label'] for r in rows], classes


def validate(values, kind, n, k):
    require(kind in KINDS, 'kind')
    require(values.ndim == 2 and values.shape[0] == n and values.shape[1] > 0, 'N x D')
    require(values.dtype.kind == 'f' and np.isfinite(values).all(), 'finite floats required')
    if kind != 'feature':
        require(values.shape[1] == k, 'score width must equal class count')
    if kind == 'probability':
        require((values >= 0).all() and np.allclose(values.sum(axis=1), 1, atol=1e-5), 'probability')


def save(path, dataset, split, ids, labels, classes, values, kind):
    """Pass actual matrix row IDs, labels and columns. Never infer order from a loader."""
    want, truth, names = expected(dataset, split)
    require(list(classes) == names, 'class order')
    ids, labels = list(ids), list(labels)
    require(len(ids) == len(labels) == len(want) and set(ids) == set(want), 'IDs')
    lookup = {x:i for i,x in enumerate(ids)}
    order = [lookup[x] for x in want]
    require([labels[i] for i in order] == truth, 'label mismatch')
    arr = np.asarray(values, dtype=np.float32)
    validate(arr, kind, len(want), len(names))
    path = Path(path)
    require(path.suffix == '.npz', 'expected .npz')
    path.parent.mkdir(exist_ok=True, parents=True)
    key = 'X' if kind == 'feature' else 'scores'
    np.savez_compressed(path, dataset=dataset, split=split, kind=kind, sample_id=want,
                        label=truth, class_names=names, **{key: arr[order]})


def load(path, dataset, split, kind):
    ids, truth, names = expected(dataset, split)
    with np.load(path, allow_pickle=False) as data:
        for key, value in [('dataset',dataset), ('split',split), ('kind',kind),
                           ('sample_id',ids), ('label',truth), ('class_names',names)]:
            require(np.array_equal(data[key], value), f'{path}: {key}')
        x = data['X' if kind == 'feature' else 'scores']
    validate(x, kind, len(ids), len(names))
    return x


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=SIZES)
    parser.add_argument('split', choices=SPLITS)
    parser.add_argument('kind', choices=KINDS)
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    print('OK', load(args.path, args.dataset, args.split, args.kind).shape)
