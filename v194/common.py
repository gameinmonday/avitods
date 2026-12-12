"""Shared diagnostics and holdout comparison for trials based on deterministic history features."""
from v186.context import dataset,PreparedNDCG,ROOT,np,pd,ci,digest,original,write,current,trial,against
from v183.duplicate import shifts,WORDS
from scipy.optimize import brentq
import json

class Residuals:
    """Top-16 allocation fitted on each exploratory date. No residuals go into inference."""
    def __init__(self,b,a,z,k=16):
        assert int(b.d.name) in (0,1,2)
        self.s=s=current(b,a,z)[0]
        self.b=b
        self.day=int(b.d.name)
        self.m=m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        rank=np.arange(len(s))-np.repeat(b.starts,b.sizes)
        self.ix=ix=np.lexsort((b.d.item,-s,b.d.group))[rank<k]
        self.first=first=np.r_[0,np.flatnonzero(np.diff(b.d.group[ix]))+1]
        n=np.diff(np.r_[first,len(ix)])
        self.actual=y=b.d.y[ix]/np.repeat(np.maximum(1,m.ideal),n)
        mass=np.add.reduceat(y,first)
        def mean(k):
            e=np.exp(k*s[ix])
            return e*np.repeat(mass/np.add.reduceat(e,first),n)
        self.temp=t=brentq(lambda k:(y-mean(k))@s[ix],.05,1.5)
        self.expected=mean(t)
        self.observed=(b.d.y[ix]==3)
        self.eligible=np.repeat(m.ideal>0,n)
        self.records=[]
    def add(self,key,v):
        x=v[self.ix].astype(float)
        assert np.isfinite(x).all()
        d=np.add.reduceat((self.actual-self.expected)*x,self.first)
        den=np.sum(self.expected*x*x)
        self.records.append(dict(day=self.day,key=key,estimate=d.sum(),var=d@d,mass=den,n=int(np.count_nonzero(x)),
                            eligible=int(np.count_nonzero(x*self.eligible)),contacts=int(np.count_nonzero(self.observed*x)),
                            observed=self.actual@x,expected=self.expected@x))
    def bins(self,key,f,mask,cuts):
        code=np.searchsorted(cuts,f)
        for k,last in enumerate([*cuts,'inf']):
            self.add(f'{key}_le{last}',mask&(code==k))

def analyze(out,study,limit=15):
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    for day in range(3):
        b,a,z=dataset(day)
        r=Residuals(b,a,z)
        study(r,b,a)
        print(day,round(r.temp,4),len(r.records),flush=True)
        records.extend(r.records)
    t=pd.DataFrame(records)
    t.to_csv(out/'early.csv',index=False)
    s=t.groupby('key')[['estimate','var','mass','n','eligible','contacts','observed','expected']].sum()
    s['z']=s.estimate/np.sqrt(s['var'])
    s['slope']=s.estimate/s.mass
    f=s.join(t.pivot(index='key',columns='day',values='estimate')).sort_values('z',ascending=False,key=abs)
    f.to_csv(out/'early_summary.csv')
    print(f[f.mass>10].head(limit).round(3).to_string())

def gap_data():
    archive=ROOT/'results_v183/gap/.scratch'
    assert digest(archive/'base_full.npy')==json.loads((archive/'trial.json').read_text())['base_full_sha256']
    b,a,z=dataset(4)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    assert ok.sum()==6397
    base=np.load(archive/'base_full.npy')
    x=np.load(WORDS/'signatures_train.npy',mmap_mode='r')[b.d.rows,0]
    offset=shifts(b,a,x)['expensive']
    np.testing.assert_array_equal(offset,np.load(archive/'offsets.npz')['expensive_0'])
    prior=base+offset
    assert abs(m.mean(prior)-.3077665535445751)<1e-14
    group=original().set_index('query_index').loc[m.group_ids[ok],'component'].to_numpy()
    return b,a,z,m,prior,group

def gap(out,folder,changes):
    b,a,z,m,prior,group=gap_data();ok=m.ideal>0
    oof=current(b,a,z)[0]
    ref=pd.read_csv(folder/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[m.group_ids[ok]]
    rows=[]
    def actions(v):
        rank=np.arange(len(v))-np.repeat(b.starts,b.sizes)
        r=np.lexsort((b.d.item,-v,b.d.group))
        y=b.d.y[r]
        t=(y==3)*(rank<10)
        cnt=np.add.reduceat(t.astype(int),b.starts)[ok]
        gain=np.add.reduceat(3*t/np.log2(2+rank),b.starts)[ok]/m.ideal[ok]
        return cnt.sum(),gain.mean()
    n0,c0=actions(prior)
    for k,d in changes(b,a).items():
        np.testing.assert_array_equal(m.per_query(oof+d)[ok],ref[k])
        v=prior+d
        delta=m.per_query(v)[ok]-m.per_query(prior)[ok]
        info=ci(delta,np.ones(len(delta)),group)
        n,c=actions(v)
        rows.append(dict(model=k,n=len(delta),ndcg=m.mean(v),v183=m.mean(prior),delta=delta.mean(),
                 low95=info['ci95'][0],high95=info['ci95'][1],contact_slots=int(n-n0),contact_delta=c-c0,
                 wins=int(np.sum(delta>1e-14)),losses=int(np.sum(delta< -1e-14))))
    out.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame(rows)
    t.to_csv(out/'full.csv',index=False)
    print(t.to_string(index=False),flush=True)

def evaluate(source,spec,folder,changes,names):
    def score(b,a,z):
        base=current(b,a,z)[0]
        d=changes(b,a)
        coverage={k:dict(rows=int(np.count_nonzero(x)),queries=int(np.logical_or.reduceat(x!=0,b.starts).sum())) for k,x in d.items()}
        write(folder/f'coverage_{b.d.name}.json',coverage)
        return {k:base+x for k,x in d.items()}
    trial(source,spec,folder,score,names)
    against(folder,names)
    gap(folder.parent/'gap',folder,changes)
