"""Paired V150 comparison against the workshop and donor corrections."""
import json
from types import SimpleNamespace
from v157.workshop import OUT,NORMAL,SERVICE,DONOR
from v151.context import ROOT,np,pd,write,digest,trial,current,against
from v138.cache import OUT as CACHE
from evaluate import group_starts

NAMES=['workshop','service','donor']
SPEC=dict(primary='workshop',anchor='V150 both',
    source={p:digest(ROOT/p) for p in ['v157/workshop.py','v151/context.py']},
    hypothesis='A repair fee or the price of a damaged donor can be misread as a bargain price for an ordinary product. Both are more likely to be off-intent in a slate dominated by intact goods.',
    rule='At least three ordinary offers with positive price and at least 75 percent of all listings marked ordinary. No explicit service, parts or damage request, skip already viewed listings and business category 116. Subtract .24 for a service-only title. For damaged or dismantled offers also require a price greater than zero and at most half the ordinary median. No weights fit after inspecting the labels.',
    controls='Apply service-only and donor-only deductions separately.',
    gate='Positive early, D3 with 3/5 parts, D4, late, all, weighted late and all vs V150. Direct contact contribution must not decrease. Stress and gap required before release. Dates reused.')


def changes(b,a,raw):
    role=raw%4
    ask=np.logical_or.reduceat(raw>=4,b.starts)
    ordinary=role==NORMAL
    priced=ordinary&(a[:,1]>0)&np.isfinite(a[:,1])
    count=np.add.reduceat(ordinary,b.starts,dtype=np.int64)
    n=np.add.reduceat(priced,b.starts,dtype=np.int64)
    sale=(4*count>=3*b.sizes)&(n>=3)&~ask
    available=np.repeat(sale,b.sizes)&(a[:,8]==0)&(a[:,3]!=116)
    service=available&(role==SERVICE)
    donor=available&(role==DONOR)&(a[:,1]>0)
    for g in np.flatnonzero(np.logical_or.reduceat(donor,b.starts)):
        sl=slice(b.starts[g],b.starts[g]+b.sizes[g])
        price=a[sl,1].astype(float)
        donor[sl]&=price<=.5*np.median(price[priced[sl]])
    return dict(workshop=-.24*(service|donor),service=-.24*service,donor=-.24*donor)


def fixtures():
    b=SimpleNamespace(starts=np.arange(0,40,5),sizes=np.full(8,5))
    a=np.zeros((40,9));a[:,1]=np.tile([50.,100.,100.,100.,100.],8)
    raw=np.zeros(40,np.uint8)
    raw[::5]=DONOR
    raw[5]=SERVICE;a[5,1]=150.
    a[10,1]=51.
    a[15,8]=1
    raw[21]=SERVICE
    raw[25:30]+=4
    a[30,3]=116
    a[35,1]=0.
    result=changes(b,a,raw)
    np.testing.assert_array_equal(np.flatnonzero(result['workshop']),[0,5])
    np.testing.assert_array_equal(result['workshop'],result['service']+result['donor'])


def delta(b,a):
    part='test' if b.d.name=='test' else 'train'
    x=np.load(OUT/f'{part}.npy',mmap_mode='r')[b.d.rows]
    updates=changes(b,a,x)
    np.testing.assert_array_equal(updates['workshop'],updates['service']+updates['donor'])
    return updates


def coverage(b,d):
    return {k:dict(rows=int((v!=0).sum()),queries=int(np.logical_or.reduceat(v!=0,b.starts).sum())) for k,v in d.items()}


def score(b,a,z):
    baseline=current(b,a,z)[0]
    d=delta(b,a)
    write(OUT/f'coverage_{b.d.name}.json',coverage(b,d))
    return {k:baseline+v for k,v in d.items()}


def test_coverage():
    def col(k):
        return np.load(ROOT/f'cache/{k}_test.npy',mmap_mode='r')
    g,d,a=map(col,['g','day','X'])
    checks={}
    for day in np.unique(d):
        ix=np.flatnonzero(d==day)
        starts=group_starts(g[ix])
        b=SimpleNamespace(d=SimpleNamespace(name='test',rows=ix),starts=starts,sizes=np.diff(np.r_[starts,len(ix)]))
        checks[str(day)]=coverage(b,delta(b,a[ix]))
    write(OUT/'coverage_test.json',checks)


def audit():
    data=pd.read_csv(OUT/'vs_v150.csv',float_precision='round_trip')
    actions=pd.read_csv(OUT/'actions_vs_v150.csv',float_precision='round_trip')
    direct=[]
    periods=[(str(i),actions.day==i) for i in range(5)]
    periods.extend([('early',actions.day<3),('late',actions.day>=3),('all',actions.day>=0)])
    for label,keep in periods:
        x=actions[keep].drop(columns='day').groupby('name').sum()
        x['opens']=x.weighted_opens/x.n
        x['contacts']=x.weighted_contacts/x.n
        x['period']=label
        ref=data[data.period==label].set_index('model').loc[x.index]
        np.testing.assert_allclose(x.opens+x.contacts,ref.delta,atol=2e-15,rtol=0)
        direct.append(x.reset_index())
    parts=pd.concat(direct)
    parts.to_csv(OUT/'direct.csv',index=False)
    checks={}
    for k in NAMES:
        q=data[data.model==k].set_index('period')
        status={p:bool(q.loc[p,'delta']>1e-14) for p in ['early','3','4','late','all']}
        status.update({p+'_weighted':bool(q.loc[p,'weighted_delta']>1e-14) for p in ['all','late']})
        n=int((q.loc[q.index.str.startswith('d3_'),'delta']>1e-14).sum())
        status['folds']=n>=3
        status['contacts']=bool(parts[(parts.name==k)&(parts.period=='all')].contacts.iloc[0]>=-1e-14)
        checks[k]=dict(criteria=status,fold_wins=n,passed=all(status.values()))
    write(OUT/'gate.json',checks)


if __name__=='__main__':
    if not (CACHE/'manifest.json').exists():
        raise RuntimeError('Build the frozen V138 predictions first.')
    fixtures()
    test_coverage()
    trial('v157/trial.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
    audit()
