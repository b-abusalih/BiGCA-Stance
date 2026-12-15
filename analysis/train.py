"""Optional inference check, lexical refit or complete neural retraining.
All weights are fitted on the training partition and selected by validation only.
Run 'python train.py ../data check' to verify the checkpoint with the numeric inputs.
"""
from calibrate import HERE,SEEDS
from corpus import load,indices,tok,vocab_for
import os,sys,math,json,random
from pathlib import Path
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from scipy.sparse import hstack
L=32
OUT=HERE/'refit'
class Net(nn.Module):
    def __init__(self,mode,n):
        super().__init__()
        self.mode=mode
        h=32
        self.emb=nn.Embedding(n,h,padding_idx=0)
        self.conv=nn.Conv1d(h,h,3,padding=1)
        self.proj=nn.Linear(4*h,h)
        self.gate=nn.Linear(4*h,h)
        self.head=nn.Sequential(nn.Linear(h if mode in ('reply','brand') else 4*h,h),
                                nn.ReLU(),nn.Dropout(.25),nn.Linear(h,3))
        self.drop=nn.Dropout(.15)
    def enc(self,x):
        m=x.ne(0)
        e=self.drop(self.emb(x))
        h=F.relu(self.conv(e.transpose(1,2)).transpose(1,2))+e
        return h,m
    def pool(self,h,m):
        return (h*m.unsqueeze(-1)).sum(1)/m.sum(1,keepdim=True).clamp_min(1)
    def align(self,x,y,mx,my):
        s=x@y.transpose(1,2)/(x.shape[-1]**.5)
        s=s.masked_fill(~my[:,None,:],-1e4)
        a=s.softmax(-1)@y
        z=torch.cat([x,a,x-a,x*a],-1)
        p=torch.tanh(self.proj(z))
        q=torch.sigmoid(self.gate(z))
        return self.pool(q*p+(1-q)*x,mx)
    def forward(self,b,r):
        x,m=self.enc(b if self.mode=='brand' else r)
        rp=self.pool(x,m)
        if self.mode in ('brand','reply'):
            return self.head(rp)
        y,n=self.enc(b)
        bp=self.pool(y,n)
        if self.mode=='full':
            rp=self.align(x,y,m,n)
            bp=self.align(y,x,n,m)
        return self.head(torch.cat([rp,bp,rp-bp,rp*bp],-1))

def encode(col,v):
    a=np.zeros((len(col),L),np.int64)
    for i,s in enumerate(col):
        z=[v.get(w,1) for w in tok(s)[:L]]
        a[i,:len(z)]=z
    return torch.from_numpy(a)
def macro(y,p):
    return float(f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0))
def count(ix):
    return math.ceil(len(ix)/128)
def svm(d):
    tr,va,te=indices(d);ix=np.r_[tr,va,te];xs={}
    for c in ['r','b']:
        matrices=[]
        for analyzer,ngram in [('word',(1,2)),('char',(3,5))]:
            vectorizer=TfidfVectorizer(analyzer=analyzer,ngram_range=ngram,min_df=2,max_features=20000,sublinear_tf=True)
            vectorizer.fit(d.iloc[tr][c]);matrices.append(vectorizer.transform(d.iloc[ix][c]))
        xs[c]=hstack(matrices).tocsr()
    for m,X in [('SVM_reply',xs['r']),('SVM_brand',xs['b']),('SVM_pair',hstack([xs['r'],xs['b']]).tocsr())]:
        clf=LinearSVC(C=1,class_weight='balanced',random_state=42)
        clf.fit(X[:len(tr)],d.y.to_numpy()[tr])
        a=clf.decision_function(X[len(tr):])
        z={'validation':a[:len(va)],'test':a[len(va):]}
        np.savez_compressed(OUT/(m+'.npz'),**z)
        for part,value in z.items():
            ref=np.load(HERE/'scores'/(part+'.npz'))[m]
            np.testing.assert_array_equal(value.argmax(1),ref.argmax(1))
            print(m,part,'max margin deviation',np.max(abs(value-ref)))
def neural(d,mode,encoded=None):
    tr,va,te=indices(d);y=d.y.to_numpy();Y=torch.from_numpy(y)
    if encoded is None:
        v=vocab_for(d,tr)
        B,R=encode(d.b,v),encode(d.r,v)
        vocab_size=len(v)+2
    else:
        B,R=map(torch.from_numpy,encoded)
        vocab_size=3633
    w=torch.tensor(len(tr)/(3*np.bincount(y[tr])),dtype=torch.float32)
    @torch.no_grad()
    def pred(net,indices):
        net.eval()
        return torch.cat([net(B[j],R[j]).softmax(-1) for j in np.array_split(indices,count(indices))]).numpy()
    if mode=='check':
        torch.set_num_threads(2);net=Net('full',vocab_size)
        with np.load(HERE/'scores'/'BiGCA_42.npz') as z:net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
        for label,ix in [('validation',va),('test',te)]:
            p=pred(net,ix);ref=np.load(HERE/'scores'/(label+'.npz'))['full'][0]
            np.testing.assert_array_equal(p.argmax(1),ref.argmax(1))
            np.testing.assert_allclose(p,ref,atol=2e-6,rtol=2e-5)
            print('BiGCA 42',label,'max probability deviation',abs(p-ref).max())
        return
    for model in (['brand','reply','pool','full'] if mode=='all' else [mode]):
        for seed in SEEDS:
            dest=OUT/f'{model}_{seed}.npz'
            if dest.exists():continue
            threads=2 if (model=='full' and seed==42) or (model=='reply' and seed in (42,73)) else 1
            torch.set_num_threads(threads);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            net=Net(model,vocab_size)
            opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
            best=-1
            for ep in range(1,7):
                net.train()
                for j in np.array_split(np.random.permutation(tr),count(tr)):
                    opt.zero_grad()
                    loss=F.cross_entropy(net(B[j],R[j]),Y[j],weight=w)
                    loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
                vf=macro(y[va],pred(net,va).argmax(1))
                if vf>best:
                    best=vf;best_ep=ep;state={k:z.detach().clone() for k,z in net.state_dict().items()}
            net.load_state_dict(state)
            np.savez_compressed(dest,validation=pred(net,va),test=pred(net,te))
            print(model,seed,best_ep,best,flush=True)
def combine():
    # Fresh score files go under refit. Existing study outputs remain untouched.
    for label in ('validation','test'):
        old=np.load(HERE/'scores'/(label+'.npz'))
        z={k:old[k] for k in ['row','y','group']}
        for model in ['brand','reply','pool','full']:
            z[model]=np.stack([np.load(OUT/f'{model}_{s}.npz')[label] for s in SEEDS])
        for m in ['SVM_reply','SVM_brand','SVM_pair']:z[m]=np.load(OUT/(m+'.npz'))[label]
        np.savez_compressed(OUT/(label+'.npz'),**z)
if __name__=='__main__':
    file,mode=sys.argv[1:3]
    OUT.mkdir(exist_ok=True)
    assert mode in ['check','all','svm','brand','reply','full','pool','combine']
    if Path(file).is_dir():
        if mode in ('svm','combine'):
            raise SystemExit('Refitting a lexical model requires the authorised study CSV.')
        from inputs import load_arrays
        d,B,R=load_arrays(file)
        neural(d,mode,(B,R))
    else:
        d=load(file)
        if mode in ('check','svm','all'):svm(d)
        if mode not in ('svm','combine'):neural(d,mode)
        if mode in ('all','combine'):combine()
