"""Single component-held-out evaluation, including matched comparisons and class-specific errors."""
from calibrate import O,HERE,SEEDS,NAMES,checksum,vectors,infer
import numpy as np,pandas as pd,json
from sklearn.metrics import precision_recall_fscore_support,accuracy_score,confusion_matrix
from scipy.sparse import csr_matrix
from pathlib import Path
from scipy.stats import binomtest
METRICS=['accuracy','precision','recall','f1']
BASE={'majority':'Majority','SVM_brand':'Brand SVM','SVM_reply':'Reply SVM','SVM_pair':'Paired SVM','brand':'Brand CNN','reply':'Reply CNN','pool':'Pooled CNN','full':'BiGCA'}
LABELS=['Favour','Neutral','Against']
def div(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
def metrics(c):
    d=np.diagonal(c,axis1=-2,axis2=-1)
    row,col=c.sum(-1),c.sum(-2)
    return np.stack([div(d.sum(-1),row.sum(-1)),div(d,col).mean(-1),div(d,row).mean(-1),div(2*d,row+col).mean(-1)],-1)
def predictions(data):
    x={'Majority':np.full(len(data['group']),2,dtype=int)}
    for k in ['SVM_brand','SVM_reply','SVM_pair']:x[BASE[k]]=data[k].argmax(1)
    for k in ['brand','reply','pool','full']:x[BASE[k]]=data[k].astype(float).mean(0).argmax(1)
    pars=json.loads((O/'coefficients.json').read_text())
    probs={}
    for k,name in NAMES.items():
        p=pars[k]
        probs[k]=infer(vectors(data,k,p['form']),np.array(p['weights']))
        x[name]=probs[k].argmax(1)
    return x,probs
def write(name,rows):
    df=pd.DataFrame(rows)
    df.to_csv(O/(name+'.csv'),index=False,float_format='%.10f')
    return df
def run():
    data=dict(np.load(HERE/'scores'/'test.npz',allow_pickle=False))
    pred,prob=predictions(data)
    np.savez_compressed(O/'calibrated_probabilities.npz',**prob)
    y=data['y'];groups,ix=np.unique(data['group'],return_inverse=True);G=len(groups)
    assert G==730 and len(y)==2427
    assert not set(np.load(HERE/'scores'/'validation.npz')['group'])&set(groups)
    write('predictions',dict(record_id=data['row'],group=data['group'],truth=y,**pred))
    rng=np.random.default_rng(2026)
    weights=np.stack([np.bincount(rng.integers(G,size=G),minlength=G) for _ in range(5000)]).astype(float)
    summary=[];perclass=[];conf=[];effects=[];ablation=[];indiv=[];paired=[];deletes=[]
    dist={};theta={};minus={}
    for m,z in pred.items():
        hist=np.bincount(9*ix+3*y+z,minlength=G*9).reshape(G,9)
        mat=hist.sum(0).reshape(3,3)
        assert np.array_equal(mat,confusion_matrix(y,z,labels=range(3)))
        t=metrics(mat);theta[m]=t
        p,r,f,s=precision_recall_fscore_support(y,z,labels=range(3),zero_division=0)
        np.testing.assert_allclose(t,[accuracy_score(y,z),p.mean(),r.mean(),f.mean()],atol=1e-13)
        dist[m]=metrics((csr_matrix(hist.T)@weights.T).T.reshape(-1,3,3))
        minus[m]=metrics(mat[None,:,:]-hist.reshape(-1,3,3))[:,3]
        lo,hi=np.quantile(dist[m][:,3],[.025,.975])
        equal=metrics((hist/hist.sum(1,keepdims=True)).sum(0).reshape(3,3))[3]
        summary.append(dict(model=m,correct=np.trace(mat),**dict(zip(METRICS,t)),f1lo=lo,f1hi=hi,equal_group_f1=equal))
        for j,name in enumerate(LABELS):
            perclass.append(dict(model=m,label=name,support=int(s[j]),precision=p[j],recall=r[j],f1=f[j]))
            conf.append(dict(model=m,actual=name,**dict(zip(LABELS,mat[j]))))
    for left in ['Calibrated BiGCA','BiGCA']:
        for right in pred:
            if left==right:continue
            point=theta[left]-theta[right]
            lo,hi=np.quantile(dist[left]-dist[right],[.025,.975],axis=0)
            for k,met in enumerate(METRICS):
                effects.append(dict(left=left,right=right,metric=met,delta=point[k],lower=lo[k],upper=hi[k]))
            a=pred[left]==y;b=pred[right]==y
            paired.append(dict(left=left,right=right,both_correct=int((a&b).sum()),left_only=int((a&~b).sum()),right_only=int((~a&b).sum()),both_wrong=int((~a&~b).sum()),disagree=int((pred[left]!=pred[right]).sum())))
            if left=='Calibrated BiGCA':
                for j,g in enumerate(groups):
                    deletes.append(dict(comparator=right,omitted=int(g),size=(ix==j).sum(),delta=minus[left][j]-minus[right][j]))
    for k in ['brand','reply','pool','full']:
        for seed,probs in zip(SEEDS,data[k]):
            m=metrics(confusion_matrix(y,probs.argmax(1),labels=range(3)))
            indiv.append(dict(model=BASE[k],seed=seed,**dict(zip(METRICS,m))))
    print(write('performance',summary).round(5).to_string(index=False))
    print(write('differences',effects).query("left=='Calibrated BiGCA' and metric=='f1'").round(5).to_string(index=False))
    print(write('paired_decisions',paired).query("left=='Calibrated BiGCA'").to_string(index=False))
    write('per_class',perclass);write('confusion',conf)
    write('leave_one_group_out',deletes)
    write('individual_fits',indiv)
    # Source label contributions to the net change in correct decisions
    rows=[]
    for comp in pred:
        for j,label in enumerate(LABELS):
            a=(pred['Calibrated BiGCA']==y);b=pred[comp]==y
            rows.append(dict(comparator=comp,label=label,corrected=int(((y==j)&a&~b).sum()),lost=int(((y==j)&~a&b).sum())))
    write('class_transitions',rows)
if __name__=='__main__':run()
