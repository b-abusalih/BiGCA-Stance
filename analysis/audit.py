"""Descriptive checks of clustering and errors. Raw messages never appear in outputs."""
from corpus import load
from calibrate import HERE,O
import sys,pandas as pd,numpy as np
def run(file):
    d=load(file)
    a=d[d.source=='original'].copy()
    b=a.groupby('b').y.transform('nunique')>1
    r=a.groupby('r').y.transform('nunique')>1
    assert (a.b.nunique(),a.r.nunique(),a[b].b.nunique(),a[r].r.nunique(),b.sum(),r.sum(),(b&r).sum())==(8024,6532,1407,25,4693,199,11)
    a['mixed_b']=b.astype(int);a['mixed_r']=r.astype(int);a['both']=(b&r).astype(int)
    a['template']=a.b.str.contains(r"(?:we're|we are) addressing ").astype(int)
    a['missing_brand_marker']=a.b.str.contains('no brand tweet').astype(int)
    s=a.groupby('split').agg(rows=('y','size'),components=('source_group','nunique'),largest=('source_group',lambda x:x.value_counts().max()),brand_texts=('b','nunique'),reply_texts=('r','nunique'),mixed_brand=('mixed_b','sum'),mixed_reply=('mixed_r','sum'),both_mixed=('both','sum'),template=('template','sum'),placeholder=('missing_brand_marker','sum'))
    print(s.to_string())
    s.to_csv(O/'source_diagnostics.csv')
    p=pd.read_csv(O/'predictions.csv').merge(a,on='record_id',validate='one_to_one')
    assert len(p)==2427 and (p.truth==p.y).all()
    L='Lexical calibration';B='Calibrated BiGCA'
    q=p[p[L]!=p[B]].copy()
    assert len(q)==7
    q['normalised_repeats']=q.groupby('r').r.transform('size')
    q['direction']=np.where(q.y==q[B],'recovered',np.where(q.y==q[L],'lost','both wrong'))
    print(q[['source_group','direction','normalised_repeats']])
    q[['record_id','source_group','truth',L,B,'normalised_repeats','direction']].to_csv(O/'changed_decisions.csv',index=False)
    tab=p.groupby('source_group').size()
    print('Effective number of equally sized components by pair count',len(p)**2/sum(tab**2))
    print('Component size',tab.describe())
    print('Favour predictions by source label')
    print(pd.crosstab(p.truth,p[B]))
    assert len(q[(q.normalised_repeats==3)&(q.direction=='lost')])==3
if __name__=='__main__':run(sys.argv[1])
