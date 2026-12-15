"""Recover the worked example from the archived network and either numeric inputs or the study CSV."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.special import softmax, expit
import pandas as pd
base=Path(__file__).resolve().parent
rep=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(rep))
from corpus import load,indices,vocab_for,tok
input_path=Path(sys.argv[2]).resolve()
if input_path.is_dir():
    from inputs import load_arrays
    d,B,R=load_arrays(input_path)
    train,_,test=indices(d)
else:
    d=load(input_path);train,_,test=indices(d);v=vocab_for(d,train)
scores=np.load(rep/'scores'/'test.npz',allow_pickle=False)
w=dict(np.load(rep/'scores'/'BiGCA_42.npz'))
np.testing.assert_array_equal(scores['row'],d.record_id.iloc[test].to_numpy())
def inputs(col):
    if input_path.is_dir():
        return (R if col=='r' else B)[test]
    z=np.zeros((len(test),32),dtype=int)
    for i,t in enumerate(d[col].iloc[test]):
        ids=[v.get(s,1) for s in tok(t)[:32]]
        z[i,:len(ids)]=ids
    return z
def enc(x):
    em=w['emb.weight'][x]
    v=np.pad(em,((0,0),(1,1),(0,0)))
    conv=sum(v[:,j:j+32]@w['conv.weight'][:,:,j].T for j in range(3))+w['conv.bias']
    return em+np.maximum(0,conv),x>0
def aff(h,k):return h@w[k+'.weight'].T+w[k+'.bias']
def align(x,mx,y,my):
    dots=x@y.swapaxes(1,2)/np.sqrt(32.)
    a=softmax(np.where(my[:,None,:],dots,-1e4),-1)
    yhat=a@y
    z=np.concatenate([x,yhat,x-yhat,x*yhat],axis=-1)
    g=expit(aff(z,'gate'));c=np.tanh(aff(z,'proj'))
    u=g*c+(1-g)*x
    return (u*mx[:,:,None]).sum(1)/mx.sum(1,keepdims=True),a
x,m=enc(inputs('r'));y,n=enc(inputs('b'))
r,rb=align(x,m,y,n);b,br=align(y,n,x,m)
vec=np.concatenate([r,b,r-b,r*b],-1)
p=softmax(aff(np.maximum(0,aff(vec,'head.0')),'head.3'),-1)
ref=scores['full'][0];print('max probability difference',abs(p-ref).max())
np.testing.assert_allclose(p,ref,atol=3e-6,rtol=1.e-5)
np.testing.assert_array_equal(p.argmax(1),ref.argmax(1))
i=np.flatnonzero(scores['row']=='OR10867').item()
assert m[i].sum()==28 and n[i].sum()==16 and scores['y'][i]==1
reply=['Greeting','Enquiry','Department','Location','Thanks']
brand=['Greeting','Response','Loan topic','DM request','Sign-off']
bound_r=[0,10,18,22,26,28];bound_b=[0,3,6,9,14,16]
def summarise(a,row,col):
    agg=np.array([[a[j:k,l:h].sum(1).mean() for l,h in zip(col,col[1:])] for j,k in zip(row,row[1:])])
    np.testing.assert_allclose(agg.sum(1),1)
    return agg
for key,mat,labels,cols,qr,kc in [('rb',rb,reply,brand,bound_r,bound_b),('br',br,brand,reply,bound_b,bound_r)]:
    z=summarise(mat[i],qr,kc)
    print(key, np.round(100*z,1))
    pd.DataFrame(z,index=labels,columns=cols).to_csv(base/'data'/('attention_'+key+'.csv'),float_format='%.10f')
cal=np.load(rep/'outputs'/'calibrated_probabilities.npz')
prob=np.stack([ref[i],scores['full'][:,i].astype(float).mean(0),cal['full'][i],cal['lexical'][i]])
pd.DataFrame(prob,index=['BiGCA, seed 42','BiGCA ensemble','Calibrated BiGCA','Lexical calibration'],columns=['Favour','Neutral','Against']).to_csv(base/'data'/'example.csv',float_format='%.10f')
print(prob.round(4))
# Token-level evidence for the paired computation in Fig. 3. Positions are one-based in the paper.
for name,mat in [('reply',rb[i,:28,:16]),('brand',br[i,:16,:28])]:
    np.testing.assert_allclose(mat.sum(1),np.ones(len(mat)),atol=1.e-6)
    np.savetxt(base/'data'/('token_'+name+'.csv'),mat,delimiter=',',fmt='%.10g')
    print(name,mat.shape,'min & max',mat.min(),mat.max(),np.unravel_index(mat.argmax(),mat.shape))
X=x[i];A=rb[i]@y[i]
Z=np.concatenate([X,A,X-A,X*A],-1)
G=expit(aff(Z,'gate'));C=np.tanh(aff(Z,'proj'))
U=G*C+(1-G)*X
np.testing.assert_allclose(U[:28].mean(0),r[i],atol=1e-6)
j=20
print('At query 21, gate min/max',G[j].min(),G[j].max(),'peak alignment',1+rb[i,j].argmax(),rb[i,j].max())
pd.DataFrame({'Channel':np.arange(1,33),**{s:q[j] for s,q in [('X',X),('A',A),('C',C),('G',G),('U',U)]}}).to_csv(base/'data'/'gate_21.csv',index=False,float_format='%.10g')
print('Query 21',np.round(rb[i,j,:16],3))
