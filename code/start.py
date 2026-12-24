"""Start one chapter and inspect the real, currently available inputs."""
from pathlib import Path
import argparse
from check_project import ROOT, PJ3, SIZES, read, check

MODULES = {
    '01': ('hsv', 'bovw'),
    '02': ('bovw',),
    '03': ('hsv_scores', 'bovw_scores'),
    '04': (),
    '05': ('transfer_l4',),
    '06': ('hsv_scores','bovw_scores','early_scores','late_scores','scratch_logits',
           'transfer_logits','multilevel_scores','deep_scores'),
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('chapter', choices=MODULES)
    parser.add_argument('--raw-root', type=Path, default=None)
    args = parser.parse_args()
    number = args.chapter
    for ds in SIZES:
        check(ds, args.raw_root)
        splits = ('train','val') if number in ('01','02','05') else ('val',)
        for split in splits:
            loc = ROOT / 'artifacts' / ds / split
            missing = [name for name in MODULES[number] if not (loc / (name+'.npz')).is_file()]
            if missing:
                print(f'{ds}/{split} | waiting for: {", ".join(missing)}')
        if number == '06':
            for r in read(PJ3 / 'results/reproduction/comparison/summary.csv'):
                if r['dataset'] == ds:
                    print(ds, 'history', r['method'], r['correct'], '/', r['n'])
    print((ROOT / f'docs/tasks/{number}.md').read_text(encoding='utf-8'))
