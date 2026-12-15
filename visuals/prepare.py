"""Optional reconstruction of the plotting tables from BiGCA_Replication."""
from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
import shutil
base=Path(__file__).resolve().parent
dest=base/'data'
dest.mkdir(exist_ok=True)
rep=Path(sys.argv[1])
o=rep/'outputs'
for name in ('source_diagnostics','performance','confusion','per_class','differences','individual_fits','paired_decisions','class_transitions'):
    shutil.copy(o/(name+'.csv'),dest/(name+'.csv'))
cf=pd.read_csv(o/'changed_decisions.csv')
q=cf.groupby(['truth','Lexical calibration','Calibrated BiGCA','direction','normalised_repeats'],sort=False).size().reset_index(name='pairs')
assert q.pairs.sum()==7 and q.normalised_repeats.max()==3
q.to_csv(dest/'changes.csv',index=False)
h=json.load(open(rep/'scores/fit_logs.json'))
rows=[]
for fit in h:
    if 'history' not in fit:continue
    assert fit['train_size']==38644
    for a in fit['history']:
        rows.append([fit['model'],fit['seed'],a['epoch'],a['val_f1'],int(fit['epoch']==a['epoch'])])
df=pd.DataFrame(rows,columns=['model','seed','epoch','val_f1','selected'])
assert len(df)==240 and df.selected.sum()==40
df.to_csv(dest/'training.csv',index=False)
