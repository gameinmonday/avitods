"""Check quantity and unit-price wording on top of frozen V150 both."""
from v151.context import current,against,trial,write,digest,np,pd,ROOT
from v153.quantity import changes,request,parse,check
OUT=ROOT/'results_v153/quantity'
NAMES=['quantity','match','penalty']
SPEC=dict(primary='quantity',anchor='V150 both',parser=digest(ROOT/'v153/quantity.py'),
  hypothesis='A unit fee for goods advertised in multiples can be mistaken for a low total price. Use customer intent for size, bundle, lot and wholesale. Distinct from the V29 catalogue label or V5 generic number/unit overlap.',
  rule='Unseen items only. Add .10 for an explicit matching count, or a matching set, mixed lot or wholesale term when no count requested. Subtract .20 for a different explicit count or single offer for a set, if an exact alternative exists. Also subtract .20 for a cheap unit quote on a bundle or a cheap wholesale offer without an explicit retail option, a request for one item or wholesale. Require price positive and at most half the median of >=3 other positive-price offers without those pricing cues. Penalty takes priority.',
  controls='Use the same positive component only or the same negative component only.',
  gate='Positive early, D3 with three or more parts, D4, total and late, weighted late and total relative to V150 both. Nonnegative direct contact change. Require stress and temporal checks separately. Reused dates.')
def build():
    n=len(np.load(ROOT/'cache/g_train.npy',mmap_mode='r'))
    signals=np.empty((n,2),np.uint16)
    begin=0
    for frame in pd.read_csv(ROOT/'data/train.csv.gz',usecols=['query','title'],keep_default_na=False,chunksize=100000):
        idx,unique=pd.factorize(frame['query'])
        pos=slice(begin,begin+len(idx))
        signals[pos,0]=np.fromiter(map(request,unique),np.uint16)[idx]
        signals[pos,1]=np.fromiter(map(parse,frame.title),np.uint16,len(idx))
        begin+=len(idx)
    assert begin==n
    write(OUT/'parser.json',dict(rows=n,checks=check(),query_rows=int((signals[:,0]!=0).sum()),title_rows=int((signals[:,1]!=0).sum())))
    np.save(OUT/'signals.npy',signals)
    print('parsed',begin,flush=True)
def predict(b,a,z):
    parent=current(b,a,z)[0]
    q,t=np.load(OUT/'signals.npy',mmap_mode='r')[b.d.rows].T
    delta=changes(b,a,q,t)
    np.testing.assert_array_equal(delta['quantity'],delta['match']+delta['penalty'])
    assert not np.any((delta['quantity']!=0)&(a[:,8]!=0))
    eligible=np.maximum.reduceat(b.d.y,b.starts)>0
    counts={}
    for k,x in delta.items():
        active=np.logical_or.reduceat(x!=0,b.starts)
        counts[k]=dict(rows=int((x!=0).sum()),queries=int(active.sum()),eligible=int((active&eligible).sum()))
    write(OUT/f'coverage_{b.d.name}.json',counts)
    return {k:parent+x for k,x in delta.items()}

def audit():
    t=pd.read_csv(OUT/'vs_v150.csv')
    a=pd.read_csv(OUT/'actions_vs_v150.csv').drop(columns=['day']).groupby('name').sum()
    a['direct_contacts']=a.weighted_contacts/a.n
    a['direct_opens']=a.weighted_opens/a.n
    gates={}
    for k in NAMES:
        g=t[t.model==k].set_index('period')
        np.testing.assert_allclose(a.loc[k,'direct_contacts']+a.loc[k,'direct_opens'],g.loc['all','delta'],atol=1.e-14,rtol=0)
        tests={p:bool(g.loc[p,'delta']>1.e-14) for p in ('early','3','4','late','all')}
        for p in ('all','late'):tests[p+'_shift']=bool(g.loc[p,'weighted_delta']>1.e-14)
        wins=int((g.loc[g.index.str.startswith('d3_'),'delta']>1.e-14).sum())
        tests['folds']=wins>=3
        tests['direct_contact']=bool(a.loc[k,'direct_contacts']>=-1e-14)
        gates[k]=dict(fold_wins=wins,checks=tests,passed=all(tests.values()))
    a.to_csv(OUT/'direct.csv')
    write(OUT/'gate.json',gates)
if __name__=='__main__':
    check()
    build()
    trial('v153/trial.py',SPEC,OUT,predict,NAMES)
    against(OUT,NAMES)
    audit()
