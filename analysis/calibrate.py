"""Fit one score combiner for each family. Reads validation outputs only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss,f1_score
HERE=Path(__file__).resolve().parent
O=HERE/'outputs';O.mkdir(exist_ok=True)
NAMES={'lexical':'Lexical calibration','reply':'Calibrated reply CNN','pool':'Calibrated pooled CNN','full':'Calibrated BiGCA'}
SEEDS=[42,73,101,137,173,211,251,293,337,379]
def checksum(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def vectors(data,head,form):
    r,b=data['SVM_reply'],data['SVM_pair']
    columns=[r,b]
    if head!='lexical':
        probs=data[head].astype(float).mean(0)
        n=np.log(np.maximum(probs,1e-6))/4.
        columns.append(n)
    if form=='margin':
        def gap(s):
            a=np.sort(s,axis=1)
            return a[:,2:3]-a[:,1:2]
        columns.extend([b*np.exp(-gap(r)),r*np.exp(-gap(b))])
        if head!='lexical':columns.append(n*np.exp(-.5*(gap(r)+gap(b))))
    x=np.stack(columns,-1)
    return x-x.mean(axis=1,keepdims=True)
def fit(x,y):
    k=x.shape[2]
    def f(w):
        z=x@w[:k]+w[k:]
        p=softmax(z,axis=1)
        obj=(logsumexp(z,axis=1)-z[np.arange(len(y)),y]).sum()+.5*w.dot(w)
        p[np.arange(len(y)),y]-=1
        grad=np.r_[(p[:,:,None]*x).sum((0,1)),p.sum(0)]+w
        return obj,grad
    a=minimize(f,np.zeros(k+3),method='L-BFGS-B',jac=True,bounds=[(0,None)]*k+[(None,None)]*3,options={'ftol':1.e-11,'maxiter':500})
    assert a.success,a.message
    return a.x
def infer(x,w):return softmax(x@w[:-3]+w[-3:],1)
def run():
    data=dict(np.load(HERE/'scores'/'validation.npz',allow_pickle=False))
    y=data['y'];groups=data['group']
    assert len(y)==1218 and len(np.unique(groups))==548
    folds=list(GroupKFold(5).split(groups,y,groups))
    config={};table=[];out={}
    for head,name in NAMES.items():
        losses={}
        for form in ('additive','margin'):
            x=vectors(data,head,form)
            oof=np.zeros((len(y),3));ids=np.zeros(len(y),int)
            for j,(tr,va) in enumerate(folds):
                assert not set(groups[tr])&set(groups[va])
                oof[va]=infer(x[va],fit(x[tr],y[tr]));ids[va]=j+1
            losses[form]=float(log_loss(y,oof))
            table.append(dict(head=head,model=name,form=form,grouped_log_loss=losses[form],macro_f1=f1_score(y,oof.argmax(1),average='macro')))
            out[head+'_'+form]=oof
        form=min(losses,key=losses.get)
        model=fit(vectors(data,head,form),y)
        config[head]=dict(form=form,weights=model.tolist())
    for r in table:r['selected']=r['form']==config[r['head']]['form']
    pd.DataFrame(table).to_csv(O/'validation.csv',index=False,float_format='%.12f')
    np.savez_compressed(O/'validation_predictions.npz',**out,fold=ids)
    (O/'coefficients.json').write_text(json.dumps(config,indent=2))
    print(pd.DataFrame(table).round(7).to_string(index=False))
    print('Frozen specification',checksum(O/'coefficients.json'))
if __name__=='__main__':run()
