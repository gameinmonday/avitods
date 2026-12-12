"""A shared per-item LightGBM correction with local, NDCG-weighted pair gradients."""
from unittest.mock import patch
from scipy.special import expit
from v125 import boost,report
from v125.boost import ROOT,lgb,np,run,against,decompose,features,PreparedNDCG,write,History
from v111 import contacts

OUT=ROOT/'results_v137/pairs'
NAMES=['local','adjacent','undiscounted']
SPEC=dict(primary='local',anchor='V109 veto',schedule=boost.SPEC['schedule'],distance=3,
          rounds=boost.SPEC['rounds'],params=boost.PARAMS,lightgbm=lgb.__version__,
          offset=.6,shrink=.30,clip=.12,
          features='V125 context, 52 per item. No raw final score or rank in trees.',
          pairs='Freeze complete historical V109 rankings, including lexical tie-breaking. Upper position 1-10, lower one to three places down. Unequal targets only. Use absolute target difference times absolute discount difference divided by full slate IDCG. Discount is zero past ten. Multiply all pair weights by the same scalar to match total mass to the number of eligible training slates.',
          controls='Adjacent positions only with the same discount, or local three-position span weighted only by absolute target difference / IDCG. Score offset and features unchanged.',
          loss='Weighted logistic loss on the difference of 0.6*V109+f(item) at higher and lower target. Accumulate gradients and diagonal Hessian over all incident pairs at both endpoints. Train a shared function of a single candidate. Apply as V125 with centering and clipping.',
          gate=boost.SPEC['gate'])

def capture(b,x,z):
    d=b.d
    m=PreparedNDCG(d.group,d.item,d.y)
    active=m.ideal>0
    order=np.lexsort((d.item,-z,d.group))
    rows=order[np.repeat(active,m.sizes)]
    sizes=m.sizes[active]
    assert np.array_equal(d.group[rows],np.repeat(m.group_ids[active],sizes))
    gain=d.y[rows].astype(float)/np.repeat(m.ideal[active],sizes)
    return History(x[rows],z[rows],gain,sizes,m.group_ids[active])

class PairLoss:
    def __init__(self,z,gain,sizes,mode):
        assert mode in NAMES and sizes.sum()==len(z)==len(gain)
        self.sizes=sizes
        self.starts=np.cumsum(sizes)-sizes
        rank=np.arange(len(z))-np.repeat(self.starts,sizes)
        discount=(rank<10)/np.log2(rank+2.)
        radius=1 if mode=='adjacent' else SPEC['distance']
        edges=[]
        for gap in range(1,radius+1):
            i=np.flatnonzero((rank[:-gap]<10)&(rank[:-gap]+gap==rank[gap:])&(gain[:-gap]!=gain[gap:]))
            j=i+gap
            # Contiguous ranks reset to zero at every query boundary.
            diff=gain[i]-gain[j]
            weight=np.abs(diff)
            if mode!='undiscounted':weight*=discount[i]-discount[j]
            edges.append((np.where(diff>0,i,j),np.where(diff>0,j,i),weight,rank[j]>=10))
        self.win,self.lose,self.raw,cross=(np.concatenate(c) for c in zip(*edges))
        assert len(self.win)>0 and (self.raw>0).all() and (gain[self.win]>gain[self.lose]).all()
        assert np.array_equal(self.win-rank[self.win],self.lose-rank[self.lose])
        self.weight=self.raw*(len(sizes)/self.raw.sum())
        self.offset=SPEC['offset']*(z[self.win]-z[self.lose])
        self.calls=0
        self.audit=dict(pairs=len(self.raw),crossing=int(cross.sum()),crossing_fraction=float(self.raw[cross].sum()/self.raw.sum()),
                        raw_weight_sum=float(self.raw.sum()),normalized_weight_sum=float(self.weight.sum()))
    def derivatives(self,f):
        q=expit(-(self.offset+f[self.win]-f[self.lose]))
        g=self.weight*q
        h=g*(1.-q)
        def add(ix,w):return np.bincount(ix,weights=w,minlength=len(f))
        return add(self.lose,g)-add(self.win,g),add(self.win,h)+add(self.lose,h)
    def __call__(self,f,dataset):
        if self.calls==0:
            assert not np.any(f)
            np.testing.assert_array_equal(dataset.get_group(),self.sizes)
        self.calls+=1
        g,h=self.derivatives(f)
        assert np.abs(np.add.reduceat(g,self.starts)).max()<1.e-12
        assert np.isfinite(h).all() and np.all(h>=0)
        return g,h

def check():
    # For every selected edge, compare its raw weight to a full NDCG swap.
    y=np.array([0,1,3,0,0,0,0,1,0,1,3,0,1, 1,3,1,0, 1],int)
    n=np.array([13,4,1])
    group=np.repeat(np.arange(len(n)),n)
    item=np.arange(len(y))
    m=PreparedNDCG(group,item,y)
    z=-item.astype(float)/5.
    baseline=m.per_query(z)
    loss=PairLoss(z,y/np.repeat(m.ideal,n),n,'local')
    assert loss.audit['crossing']>0
    swaps=[]
    for i,j in zip(loss.win,loss.lose):
        alt=z.copy()
        alt[i],alt[j]=z[j],z[i]
        swaps.append((m.per_query(alt)-baseline)[group[i]])
    np.testing.assert_allclose(np.abs(swaps),loss.raw,atol=1.e-14,rtol=0.)
    f=np.linspace(-.2,.3,len(y))
    grad,hess=loss.derivatives(f)
    for a,d in zip((grad,hess),loss.derivatives(f+np.repeat([10.,-12.,7.],n))):
        np.testing.assert_allclose(a,d,atol=1e-14,rtol=0)
    def value(t):
        score=.6*z+t
        return loss.weight@np.logaddexp(0.,score[loss.lose]-score[loss.win])
    eps=1.e-4
    dirs=eps*np.eye(len(y))
    up=np.array([value(f+d) for d in dirs])
    down=np.array([value(f-d) for d in dirs])
    e1=float(np.max(np.abs((up-down)/(2*eps)-grad)))
    e2=float(np.max(np.abs((up+down-2*value(f))/eps**2-hess)))
    assert e1<1.e-8 and e2<1.e-6
    write(OUT/'gradient.json',dict(**loss.audit,gradient_error=e1,diagonal_hessian_error=e2,
          maximum_swap_error=float(np.max(np.abs(np.abs(swaps)-loss.raw))),shift_invariant=True))

def fit(day,mode,history,names,x,b):
    train,z,gain,sizes,ids=[np.concatenate([getattr(t,k) for t in history]) for k in ('x','score','gain','sizes','ids')]
    assert len(np.unique(ids))==len(ids) and not np.isin(ids,b.d.group[b.starts]).any()
    loss=PairLoss(z,gain,sizes,mode)
    data=lgb.Dataset(train,group=sizes,label=gain,feature_name=names)
    def objective(pred,dataset):return loss(pred,dataset)
    model=lgb.train(dict(**SPEC['params'],objective=objective),data,num_boost_round=SPEC['rounds'])
    assert loss.calls==SPEC['rounds']
    path=OUT/f'day{day}_{mode}.txt'
    model.save_model(str(path))
    del data,train
    raw=model.predict(x,num_threads=1,raw_score=True)
    np.testing.assert_allclose(raw[:1000],lgb.Booster(model_file=str(path)).predict(
         x[:1000],num_threads=1,raw_score=True),rtol=0,atol=1e-14)
    delta=raw-np.repeat(np.add.reduceat(raw,b.starts)/b.sizes,b.sizes)
    shift=np.clip(SPEC['shrink']/SPEC['offset']*delta,-SPEC['clip'],SPEC['clip'])
    assert np.isfinite(shift).all() and np.abs(shift).max()<=SPEC['clip']
    stats=dict(features=names,queries=len(sizes),rows=len(gain),trees=model.num_trees(),**loss.audit,
               feature_gain=dict(zip(names,model.feature_importance('gain').tolist())),
               max_change=float(np.abs(shift).max()),mean_abs_change=float(np.abs(shift).mean()),
               clipped=int((np.abs(shift)>=SPEC['clip']).sum()))
    print(day,mode,len(sizes),stats['pairs'],stats['trees'],stats['max_change'],flush=True)
    return shift,stats

class Trial:
    def __init__(self):self.history={}
    def __call__(self,b,a,base,v):
        day=int(b.d.name)
        anchors,parts=decompose(b,a,base,v)
        score=anchors['v109']
        x,names,stops=features(b,a,parts,score)
        assert stops['context']==52
        x=x[:,:52]
        names=names[:52]
        if day==0:self.schema=names
        assert names==self.schema
        dates=SPEC['schedule'][str(day)]
        assert dates==list(range(day-1))
        out={};audit={}
        for mode in NAMES:
            if dates:
                shift,audit[mode]=fit(day,mode,[self.history[k] for k in dates],names,x,b)
                out[mode]=score+shift
            else:out[mode]=score
        write(OUT/f'day{day}.json',dict(history=dates,fits=audit))
        if day<3:self.history[day]=capture(b,x,score)
        del x
        with patch.object(contacts,'OUT',OUT):
            contacts.decompose(b,dict(v102=anchors['v102'],v109=score,**out))
        return anchors|out

if __name__=='__main__':
    check()
    run('v137/lambda_pairs.py',SPEC,Trial(),OUT,NAMES)
    against(OUT,NAMES)
    with patch.object(report,'OUT',OUT),patch.object(report,'NAMES',NAMES):report.analyse()
