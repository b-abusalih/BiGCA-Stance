"""Validate roles, data origin and the frozen component split before fitting."""
from calibrate import HERE, checksum
import numpy as np,pandas as pd, sys,unicodedata,re
from sklearn.model_selection import GroupShuffleSplit
from collections import Counter
EXPECTED='9066085bee606e29c3320787bd89413ee0c8222121a1cb98d6ba393b976047e0'
def norm(s):
 s=str(s)
 try:s=s.encode('cp1252').decode('utf8')
 except UnicodeError:pass
 s=unicodedata.normalize('NFKC',s).casefold();s=re.sub(r'https?://\S+|www\.\S+',' URL ',s);s=re.sub(r'@\w+',' USER ',s);return ' '.join(s.split())
def tok(s):
    return re.findall(r"\w+(?:['’]\w+)?|[^\w\s]",s)
def component(b, r):
    parent = {}
    def find(v):
        parent.setdefault(v,v)
        while parent[v]!=v:
            parent[v]=parent[parent[v]]
            v=parent[v]
        return v
    for x,y in zip(b,r):
        parent[find(('b',x))]=find(('r',y))
    return np.array([str(find(('b',x))) for x in b])
def load(file):
    from pathlib import Path
    assert checksum(Path(file))==EXPECTED
    d=pd.read_csv(file,keep_default_na=False,dtype=str)
    assert len(d)==42289 and d.record_id.is_unique
    d['b']=d.brand_tweet.map(norm);d['r']=d.customer_reply.map(norm);d['y']=d.stance.astype(int)
    assert not d.duplicated(['b','r']).any() and set(d.y)=={0,1,2}
    a=d[d.source=='original']
    g=d[d.source=='synthetic']
    assert list(a.index)==list(range(12289)) and len(g)==30000
    assert g.groupby('y').size().to_list()==[10000]*3 and set(g.split)=={'train'}
    for col in ['b','r']:
        assert not set(g[col])&set(a[col])
        assert d.groupby(col).split.nunique().max()==1
    raw_groups=component(a.b,a.r)
    groups=pd.factorize(raw_groups)[0]
    np.testing.assert_array_equal(groups,a.source_group.str[1:].astype(int))
    tv,te=next(GroupShuffleSplit(n_splits=1,random_state=42,test_size=.2).split(a,a.y,raw_groups))
    t0,v0=next(GroupShuffleSplit(n_splits=1,random_state=43,test_size=.1875).split(a.iloc[tv],a.y.iloc[tv],raw_groups[tv]))
    for lab,idx in [('train',tv[t0]),('validation',tv[v0]),('test',te)]:
        np.testing.assert_array_equal(idx,np.flatnonzero(a.split==lab))
        if lab!='train':
            z=np.load(HERE/'scores'/(lab+'.npz'))
            for v,k in [(a.record_id.to_numpy()[idx],'row'),(groups[idx],'group'),(a.y.to_numpy()[idx],'y')]:
                np.testing.assert_array_equal(v,z[k])
    return d
def vocab_for(d,tr):
    c=Counter(t for pair in zip(d.b.iloc[tr],d.r.iloc[tr]) for s in pair for t in tok(s))
    return {w:i+2 for i,w in enumerate([w for w,n in c.most_common(10000) if n>=2])}
def indices(d):
    return [np.flatnonzero(d.split==s) for s in ['train','validation','test']]
def audit(d):
    tr,va,te=indices(d)
    assert (len(tr),len(va),len(te))==(38644,1218,2427)
    v=vocab_for(d,tr);assert len(v)+2==3633
    ids=lambda s:tuple(v.get(w,1) for w in tok(s)[:32])
    b=d.b.map(ids);r=d.r.map(ids);pairs=list(zip(b,r));train={pairs[i] for i in tr}
    counts=[b.iloc[te].isin(set(b.iloc[tr])).sum(),r.iloc[te].isin(set(r.iloc[tr])).sum(),sum(pairs[i] in train for i in te)]
    assert counts==[22,0,0]
    a=d[d.source=='original']
    print('Rows',len(d),'source groups',a.source_group.nunique(),'mean tokens',d.b.map(tok).str.len().mean(),d.r.map(tok).str.len().mean())
    print('Distinct messages',a.b.nunique(),a.r.nunique(),'source reply texts with multiple labels',a.groupby('r').y.nunique().gt(1).sum())
    print('Role and pair coincidences after encoding',counts)
    print('Rows with a repeated phrase',a.b.str.contains(r"(?:we're|we are) addressing ").sum())
    print('Counts by partition and class\n',pd.crosstab(d.split,d.y))
if __name__=='__main__':audit(load(sys.argv[1]))
