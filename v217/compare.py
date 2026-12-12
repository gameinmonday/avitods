"""Replace only the proxy model in the frozen V209 directed rule."""
from v217.fit import BASE,OUT as HOME,NAMES as ALL,ROOT,np,pd,cache,write,digest,json
from v210.against import anchor,zscore,paired,cold,rerank,trial,verify,ordered,middle
from v203.check import reference
from v209.combine import offsets,changes
from v200.evaluate import source
OUT=HOME/'proxy'
NAMES=[*ALL[1:],'matched']
SPEC=dict(primary='average',anchor='V209 joint',
    source={f:digest(ROOT/f) for f in ['v217/collect.cpp','v217/collect.py','v217/fit.py','v204/rules.py','v209/combine.py']},
    design='Unchanged temporal folds and co-posting task. Keep the 48 descriptors and all V209 correction magnitudes. Compare three 125-tree boosters and three MLPs with pairwise and binary losses. Average and median are taken on the three logits (logistic regression, mean booster, mean MLP). Matched uses the mean model and matches the number of eligible pairs to the original thresholds within each date. No buyer labels for fitting.',
    gate='D0–2, D3 (three parts), D4, late, all, weighted late/all and D0→4 positive over V209. Check direct actions, repeated dates.')
def prepare(b,a,gap):
    obj=json.loads((HOME/'learn/design.json').read_text())
    assert obj['source']==digest(ROOT/'v217/fit.py') and obj['names']==ALL
    path=BASE/('gap.npy' if gap else 'train.npy')
    assert digest(path)==obj['arrays']['gap' if gap else 'train']
    pairs=np.load(BASE/'pairs.npy',mmap_mode='r')
    keep=cache('day')[pairs[:,1]]==int(b.d.name)
    ix=pairs[keep]
    s=np.load(path,mmap_mode='r')
    if not gap:s=s[keep]
    assert len(s)==len(ix)
    u=np.searchsorted(b.d.rows,ix[:,1]);v=np.searchsorted(b.d.rows,ix[:,2])
    np.testing.assert_array_equal(b.d.rows[u],ix[:,1]);np.testing.assert_array_equal(b.d.rows[v],ix[:,2])
    i=np.r_[u,v];j=np.r_[v,u];band=np.tile(ix[:,3],2)
    identical=np.tile(np.load(BASE/'z.npy',mmap_mode='r')[keep,28]>0,2)
    order=np.argsort(np.argsort(-s[:,3],kind='stable'),kind='stable')
    cheap=a[i,1]>a[j,1]
    fresh=a[i,2]>a[j,2]
    base={}
    for col,name in enumerate([*ALL,'matched']):
        def check(limit):
            if name=='matched':p=order<int((s[:,0]>=limit).sum())
            else:p=s[:,col]>=limit
            return np.tile(p,2)
        high=check(1.475);low=check(-.025)
        def any_edge(mask):
            take=np.zeros(len(a),bool)
            take[i[mask]]=True
            return take
        multi=(np.bincount(i[high]*2+band[high],minlength=2*len(a)).reshape(-1,2).max(1)>=2)
        dup=any_edge(low&identical)
        raw=.2*dup+.1*(dup&any_edge(low&cheap))+.15*any_edge(high&fresh&cheap)+.15*any_edge(high&fresh)+.15*multi
        base[name]=-np.minimum(.4,raw)
    np.testing.assert_array_equal(base['logistic']*(a[:,8]==0),offsets(b,a,gap)['directed'])
    return base
def variants(b,s,raw,seen,price):
    scores={}
    for k,d in raw.items():
        v204=ordered(b,s,rerank(b,s,d*~seen))
        scores[k]=middle(b,v204,price)
    return scores
def run(b,a,s,gap=False):
    raw=prepare(b,a,gap)
    scores=variants(b,s,raw,a[:,8]>0,changes(b,a)['combined'])
    prior=scores.pop('logistic')
    if not gap:verify(b,prior,ROOT/'results_v209/combined','joint')
    stats={k:dict(active=int(((d!=0)&(a[:,8]==0)).sum()),relative=int(((d!=raw['logistic'])&(a[:,8]==0)).sum())) for k,d in raw.items()}
    write(OUT/('gap_coverage.json' if gap else f'coverage_{b.d.name}.json'),stats)
    return scores
def gap(b,a,ref):
    init=reference(b,a,source('gap')[2])
    return run(b,a,init,True)
if __name__=='__main__':
    trial('v217/compare.py',SPEC,OUT,lambda b,a,z:run(b,a,anchor(b,a,z)),NAMES)
    paired(OUT,NAMES)
    cold(OUT,gap)
