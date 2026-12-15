"""Recompute reported values in an isolated directory and compare against the archive."""
from pathlib import Path
import os,sys,tempfile,subprocess,shutil,hashlib,json
import numpy as np,pandas as pd
base=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1')
def call(*args):
    a=subprocess.run([sys.executable,*map(str,args)],cwd=dest,env=env,encoding='utf8',stdout=subprocess.PIPE)
    if a.returncode:print(a.stdout)
    a.check_returncode()
    print('Passed',args[0])
def verify(p,q):
    if p.suffix=='.csv':
        pd.testing.assert_frame_equal(pd.read_csv(p),pd.read_csv(q),rtol=1e-6,atol=1e-7)
    elif p.suffix=='.npz':
        with np.load(p) as a,np.load(q) as b:
            assert set(a.files)==set(b.files)
            for k in a.files:np.testing.assert_allclose(a[k],b[k],rtol=1e-6,atol=1e-7)
    elif p.suffix=='.json':
        a=json.loads(p.read_text());b=json.loads(q.read_text());assert set(a)==set(b)
        for k,t in a.items():
            assert t['form']==b[k]['form']
            np.testing.assert_allclose(t['weights'],b[k]['weights'],rtol=1e-6,atol=1e-7)
    else:raise ValueError(str(q))
if __name__=='__main__':
    manifest=base/'SHA256SUMS'
    if manifest.exists():
        for row in manifest.read_text().splitlines():
            value,name=row.split('  ',1)
            assert hashlib.sha256((base/name).read_bytes()).hexdigest()==value,name
        print('Archive checksums passed')
    csv=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)
        for f in base.glob('*.py'):shutil.copyfile(f,dest/f.name)
        shutil.copytree(base/'scores',dest/'scores')
        if csv:
            call('corpus.py',csv);call('generate.py',csv)
        call('calibrate.py');call('evaluate.py')
        if csv:call('audit.py',csv)
        for f in (base/'outputs').iterdir():
            if not csv and f.name in ('source_diagnostics.csv','changed_decisions.csv'):continue
            verify(f,dest/'outputs'/f.name)
        print('All matched study outputs verified.')
        print(pd.read_csv(dest/'outputs'/'performance.csv')[['model','correct','accuracy','precision','recall','f1']].round(5).to_string(index=False))
