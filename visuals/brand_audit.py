"""Rebuild the eligibility and mention tables from the privately held workbook and eligible study CSV."""
import collections,sys,unicodedata,re
from pathlib import Path
from urllib.parse import urlsplit
import pandas as pd,numpy as np
out=Path(__file__).resolve().parent/'data'
def text(s):
    try: s=s.encode('cp1252').decode('utf8')
    except UnicodeError:pass
    s=unicodedata.normalize('NFKC',s).casefold()
    return re.sub(r'https?://\S+|www\.\S+',' URL ',s)
def norm(s):return ' '.join(re.sub(r'@\w+',' USER ',s).split())
def accounts(s):return frozenset(re.findall(r'(?<!\w)@([a-z0-9_]{1,15})(?![a-z0-9_])',s))
def main(workbook,study):
    d=pd.read_excel(workbook,dtype=str,keep_default_na=False)
    assert list(d)==['brand_tweet','customer_reply','stance'] and len(d)==17373
    for c,col in [('brand_tweet','b'),('customer_reply','r')]:
        s=d[c].map(text)
        d[col]=s.map(norm)
        d['mentions_'+col]=s.map(accounts)
    d['row']=d.index+2
    d['y']=pd.to_numeric(d.stance,errors='coerce')
    bad=~d.y.isin([0,1,2]);empty=d.b.eq('')|d.r.eq('')
    print('illegal',bad.sum(),'empty',empty.sum(),'both',(bad&empty).sum())
    a=d.loc[~(bad|empty)].copy()
    keys=['b','r'];a['pair']=a.groupby(keys,sort=False).ngroup()
    conflicts=a.groupby('pair').y.transform('nunique')>1
    print('conflicts',conflicts.sum(),a[conflicts].pair.nunique())
    keep=a.loc[~conflicts].copy()
    pair=keep.drop_duplicates(keys).set_index('pair').copy()
    csv=pd.read_csv(study,keep_default_na=False,dtype=str)
    x=csv[csv.source=='original'].copy()
    assert len(pair)==len(x)==12289 and len(a)==17355 and len(keep)==16985
    for fld in ['brand_tweet','customer_reply','stance']:
        np.testing.assert_array_equal(pair[fld].to_numpy(),x[fld].to_numpy())
    np.testing.assert_array_equal(pair.row.to_numpy(),x.record_id.str[2:].astype(int))
    pair['split']=x.split.to_numpy()
    print('distinct duplicated pairs',sum(keep.groupby('pair').size()>1))
    print(pd.crosstab(x.split,x.stance))
    print('duplicates and conflict audit')
    rows=[]
    for label,sd in [('Valid fields and code',a),('Removed for disagreement',a[conflicts]),('Consistent source rows',keep),('Redundant copies',keep[keep.duplicated(keys)]),('Eligible source pairs',pair)]:
        print(label, len(sd), sd.y.value_counts().sort_index().to_list())
        rows.append([label,len(sd),*sd.y.value_counts().sort_index().to_list()])
    pd.DataFrame(rows,columns=['Stage','Records','Favour','Neutral','Against']).to_csv(out/'source_screen.csv',index=False)
    handles=keep.groupby('pair',sort=False).mentions_r.agg(lambda x:frozenset.union(*x))
    pair['handles']=handles
    counts=collections.Counter(h for hs in handles for h in hs)
    print('handle ranks',[(h,v) for h,v in counts.most_common(25) if v>=15])
    print('pairs with handles',sum(handles.map(bool)),len(counts),'leading constituent labels:',sum(pair.handles!=pair.mentions_r))
    for col in ['b','r']:
        print(col,'median, q1, q3, n >32',pair[col].map(lambda s:len(re.findall(r"\w+(?:['’]\w+)?|[^\w\s]",s))).quantile([.5,.25,.75]).values, (pair[col].map(lambda s:len(re.findall(r"\w+(?:['’]\w+)?|[^\w\s]",s)))>32).sum())
    shown={h for h,c in counts.items() if c>=50}
    pair['marks']=handles.map(lambda hh:hh&shown)
    print('match counts',pair.marks.map(len).value_counts().to_dict())
    tab=[]
    for h in sorted(shown,key=lambda i:-counts[i]):
        raw=d.mentions_r.map(lambda x:h in x)
        flag=pair.marks.map(lambda x:h in x)
        print(h,raw.sum(),flag.sum(),pair[flag].y.value_counts().sort_index().to_list(),pair[flag].split.value_counts().to_dict(),sum(pair.mentions_r.map(lambda x:h in x)))
        tab.append([h,raw.sum(),flag.sum(),*pair[flag].y.value_counts().reindex([0,1,2],fill_value=0).to_list()])
    print('represented',pair.marks.map(bool).sum())
    print('distinct replies',pair.r.nunique(), 'mentions in brand',pair.mentions_b.map(bool).sum())
    print('inconsistent handle sets within retained pairs',sum(keep.groupby('pair').mentions_r.nunique()>1))
    print('outside shown:',pd.crosstab(pair.marks.map(bool),pair.split))
    pd.DataFrame(tab,columns=['Handle','Workbook rows','Eligible pairs','Favour','Neutral','Against']).to_csv(out/'brand_references.csv',index=False)
    sectors={'Banking':{'commbank','anz','anz_au','nab','bankwest','westpac'},
             'Telecommunications':{'telstra','optus','vodafoneau','tpg_telecom'},
             'Transport':{'uberaustralia'}}
    assert set.union(*sectors.values())==shown
    agg=[]
    for h in [*sorted(shown,key=lambda i:-counts[i]),*sectors,'Any listed handle','Any handle','No handle']:
        hh={h} if h in shown else sectors.get(h,shown)
        flag=pair.marks.map(lambda x:bool(x&hh))
        if h=='Any handle':flag=pair.handles.map(bool)
        if h=='No handle':flag=~pair.handles.map(bool)
        agg.append([h,int(flag.sum()),*pair[flag].split.value_counts().reindex(['train','validation','test'],fill_value=0).tolist(),*pair[flag].y.value_counts().reindex([0,1,2],fill_value=0).tolist()])
    totals=pd.DataFrame(agg,columns=['Reference','Eligible pairs','Train','Validation','Test','Favour','Neutral','Against'])
    totals.to_csv(out/'brand_coverage.csv',index=False)
    print('Overlap across sectors',pair.marks.map(lambda x:sum(bool(x&s) for s in sectors.values())).value_counts().to_dict())
    # Independent text check on the brand side. Filter to public Australian service domains.
    suffixes=['anz.com.au','bankwest.com.au','commbank.com.au','nab.com.au','stgeorge.com.au','westpac.com.au','telstra.com.au','optus.com.au','vodafone.com.au','tpg.com.au']
    def domains(raw):
        addresses=re.findall(r'https?://\S+|www\.\S+',raw.casefold())
        hosts={(urlsplit(q if '://' in q else 'https://'+q).hostname or '').strip('.') for q in addresses}
        return frozenset(z for z in suffixes if any(h==z or h.endswith('.'+z) for h in hosts))
    keep['links']=keep.brand_tweet.map(domains)
    pair['links']=keep.groupby('pair',sort=False).links.agg(lambda x:frozenset.union(*x))
    dr=[]
    for link in [*suffixes,'Any listed domain']:
        haslink=pair.links.map(lambda x:bool(x) if link=='Any listed domain' else link in x)
        dr.append([link,haslink.sum(),(haslink&~pair.handles.map(bool)).sum(),(haslink&~pair.marks.map(bool)).sum()])
    dom=pd.DataFrame(dr,columns=['Domain','Eligible pairs','No reply handle','No listed reply handle'])
    dom.to_csv(out/'brand_domains.csv',index=False)
    # Descriptive check on topic and reply mentions, performed after the partitions were fixed.
    fiveg=pair.b.str.contains(r'\b5g\b')
    bank=pair.marks.map(lambda hs:bool(hs&sectors['Banking']))
    checks=[['Brand text mentions 5G',fiveg.sum()],['5G and a listed banking handle in the reply',(fiveg&bank).sum()],
            ['Cross-sector mentions',(pair.marks.map(lambda x:sum(bool(x&s) for s in sectors.values()))>1).sum()],
            ['Multiple listed handles',(pair.marks.map(len)>1).sum()],
            ['At least one handle differs across consistent copies',(keep.groupby('pair').mentions_r.nunique()>1).sum()],
            ['Source pairs with the brand placeholder',pair.b.str.contains('no brand tweet').sum()]]
    pd.DataFrame(checks,columns=['Check','Eligible pairs']).to_csv(out/'source_checks.csv',index=False)
    return pair,keep,shown
if __name__=='__main__':main(*sys.argv[1:3])
