"""Verify data linkage, replay the study and reconstruct the worked example in a temporary directory."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / 'analysis'
DATA = ROOT / 'data'
sys.path.insert(0, str(ANALYSIS))
from inputs import load_arrays

def run(*args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    subprocess.run([sys.executable, *map(str,args)], check=True, env=env)

def check_tables():
    df, _, _ = load_arrays(DATA)
    generated = pd.read_csv(DATA / 'generated_messages.csv', keep_default_na=False)
    np.testing.assert_array_equal(df.loc[df.source.eq('synthetic'),'record_id'], generated.record_id)
    assert generated[['brand_tweet','customer_reply']].ne('').all().all()
    for name in ('validation','test'):
        rows = df.loc[df.split.eq(name)]
        with np.load(ANALYSIS/'scores'/f'{name}.npz', allow_pickle=False) as z:
            np.testing.assert_array_equal(rows.record_id, z['row'])
            np.testing.assert_array_equal(rows.y, z['y'])
            np.testing.assert_array_equal(rows.source_group.str[1:].astype(int), z['group'])
    pred = pd.read_csv(ANALYSIS/'outputs'/'predictions.csv')
    np.testing.assert_array_equal(pred.record_id, rows.record_id)
    np.testing.assert_array_equal(pred.truth, rows.y)
    print('Verified data for 42,289 pairs and both held-out score matrices.', flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures', action='store_true', help='Also rebuild the ten figures in temporary storage.')
    parser.add_argument('--study', type=Path, help='Optional original study CSV for text-level checks.')
    parser.add_argument('--workbook', type=Path, help='Optional source workbook, requires --study.')
    args = parser.parse_args()
    if args.workbook and not args.study:
        parser.error('--workbook requires --study')
    if not __debug__:
        raise SystemExit('Run without -O so that all checks are active.')
    for line in (ROOT/'CHECKSUMS.sha256').read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Archive content changed in {name}')
    check_tables()
    run(ANALYSIS/'replay.py', *([args.study.resolve()] if args.study else []))
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / 'visuals'
        shutil.copytree(ROOT/'visuals', work, ignore=shutil.ignore_patterns('figures','__pycache__'))
        run(work/'prepare.py', ANALYSIS)
        run(work/'trace.py', ANALYSIS, DATA)
        if args.study:
            run(ANALYSIS/'prepare_inputs.py', args.study.resolve(), Path(tmp)/'data')
            for name in ('records.csv','generated_messages.csv'):
                pd.testing.assert_frame_equal(pd.read_csv(Path(tmp)/'data'/name), pd.read_csv(DATA/name))
            with np.load(Path(tmp)/'data'/'tokens.npz') as new, np.load(DATA/'tokens.npz') as ref:
                for key in ref.files:
                    np.testing.assert_array_equal(new[key], ref[key])
        if args.workbook:
            run(work/'brand_audit.py',args.workbook.resolve(),args.study.resolve())
        for original in (ROOT/'visuals'/'data').glob('*.csv'):
            header = None if original.name.startswith('token_') else 0
            pd.testing.assert_frame_equal(pd.read_csv(work/'data'/original.name,header=header),
                                          pd.read_csv(original,header=header),rtol=1e-6,atol=1e-7)
        if args.figures:
            run(work/'figures.py')
            for ext in ['svg','pdf','png']:
                expected = {p.name for p in (ROOT/'visuals'/'figures').glob('*.'+ext)}
                actual = {p.name for p in (work/'figures').glob('*.'+ext) if p.stat().st_size>0}
                assert expected == actual and len(expected) == 10
            print('Rebuilt ten figures in three formats.')
    print('All requested checks passed.')

if __name__ == '__main__':
    main()
