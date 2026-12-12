"""Rental-intent comparison on the V142 purpose anchor."""
from v138.cache import ROOT,trial,write,digest,pd,np
from v146.baseline import anchor,compare
from v148.rental import changes,request,title,check
OUT=ROOT/'results_v148/rental'
NAMES=['cheap','minority','intent']
SPEC=dict(primary='cheap',anchor='V142 purpose',parser=digest(ROOT/'v148/rental.py'),
   hypothesis='A low rental fee can mimic an unusually affordable sale price. Use only the query, title, in-slate prices, category and prior item views. No ID or training labels in the rule.',
   rule='A title must offer rental without an explicit sale, buyout, negation or steel-products exception. Exclude business category 116 and previously viewed candidates. Require no explicit rental request, at least 3 ordinary positive-price listings, at most 25% rental-only titles, and a rental price >0 and <=25% of the ordinary median. Subtract .20.',
   controls='Minority omits the price ratio. Intent includes the primary rule, and separately adds .12 for a rental-only title if the query explicitly requests rental and an ordinary positive-price alternative exists.',
   gate='Require positive early, D3 with at least three parts, D4, late, all, weighted late and weighted all against V142 purpose. Inspect contacts and require stress and temporal gap before adoption. Repeated dates.')
def build():
    n=len(np.load(ROOT/'cache/g_train.npy',mmap_mode='r'))
    offers=np.zeros(n,np.uint8)
    asks=np.zeros(n,bool)
    begin=0
    for source in pd.read_csv(ROOT/'data/train.csv.gz',usecols=['query','title'],chunksize=100000,keep_default_na=False):
        rows=slice(begin,begin+len(source))
        i,names=pd.factorize(source['query'])
        asks[rows]=np.fromiter(map(request,names),bool)[i]
        offers[rows]=np.fromiter(map(title,source['title']),np.uint8)
        begin+=len(source)
    assert begin==n
    write(OUT/'parser.json',dict(rows=n,bins=np.bincount(offers).tolist(),ask_rows=int(asks.sum()),examples=check()))
    np.save(OUT/'offers.npy',offers)
    np.save(OUT/'asks.npy',asks)
    print(n,np.bincount(offers),flush=True)
def scoring(b,a,z):
    base=anchor(b,a,z)[0]
    signals=[np.load(OUT/(k+'.npy'),mmap_mode='r')[b.d.rows] for k in ('offers','asks')]
    delta=changes(b,a,*signals)
    assert list(delta)==NAMES
    coverage={}
    active=np.maximum.reduceat(b.d.y,b.starts)>0
    for k,x in delta.items():
        affected=np.logical_or.reduceat(x!=0,b.starts)
        coverage[k]=dict(up=int((x>0).sum()),down=int((x<0).sum()),slates=int(affected.sum()),eligible=int((active&affected).sum()))
    write(OUT/f'coverage_{b.d.name}.json',coverage)
    return {k:base+x for k,x in delta.items()}
def audit():
    t=pd.read_csv(OUT/'vs_v142.csv')
    a=pd.read_csv(OUT/'actions_vs_v142.csv').drop(columns=['day']).groupby('name').sum()
    a['direct_contacts']=a.weighted_contacts/a.n
    a['direct_opens']=a.weighted_opens/a.n
    gates={}
    for k in NAMES:
        g=t[t.name==k].set_index('period')
        np.testing.assert_allclose(a.loc[k,'direct_contacts']+a.loc[k,'direct_opens'],g.loc['all','delta'],atol=1.e-14,rtol=0)
        tests={p:bool(g.loc[p,'delta']>1.e-14) for p in ('early','3','4','late','all')}
        for p in ('all','late'):tests[p+'_shift']=bool(g.loc[p,'weighted_delta']>1.e-14)
        wins=int((g.loc[g.index.str.startswith('d3_'),'delta']>1.e-14).sum())
        tests['folds']=wins>=3
        gates[k]=dict(fold_wins=wins,checks=tests,passed=all(tests.values()))
    a.to_csv(OUT/'direct.csv')
    write(OUT/'gate.json',gates)
if __name__=='__main__':
    check()
    build()
    trial('v148/trial.py',SPEC,OUT,scoring,NAMES)
    compare(OUT,NAMES)
    audit()
