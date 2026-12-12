"""Paired replay of three seven-seed variants and independent recovery of the first seed."""
import resource
import hashlib
from v168 import stress as previous
from v168.stress import (parent,read,CUTS,DAYS,REPS,ROOT,V118,model_dir,stress79,u,tiny,
    SlateNet,torch,write,pd,json,np,patch,digest,stress131,fitted,dataset)
from v172 import seeds as study
from v172.seeds import SEEDS,OUT as trial,r
from v171 import stress as original
from v168.recover import OUT as V168,pairs,examples
OUT=ROOT/'results_v172/stress'
CANDIDATES=study.NAMES
NAMES=CANDIDATES+original.NAMES
REFS=['v161','v150']
BRANCHES=[*NAMES,*REFS,'intermittent']

def train():
    history=[]
    for day in range(3):
        b,a,_=dataset(day)
        d=pairs(b,a)
        assert len(d.row)==json.loads((V168/f'coverage_{day}.json').read_text())['pairs']
        history.append(examples(d))
        del b,a,d
    assert len(set(SEEDS))==len(SEEDS)==7 and SEEDS[0]==r.SPEC['seed']
    nets=study.models(history)
    print('frozen',SEEDS,flush=True)
    return nets

class Transfer(previous.Transfer):
    def calculate(self,horizon):
        a=self.a.copy()
        hide=(a[:,8]>0)&(a[:,10]<horizon)
        a[hide,8]=0.
        d=pairs(self.b,a)
        assert not hide[d.source].any()
        assert np.all(a[d.source,8]>0) and np.all(a[d.source,10]>=horizon)
        np.testing.assert_array_equal(d.viewed,a[d.row,8]>0)
        if horizon==0:
            ref=json.loads((V168/f'coverage_{self.day}.json').read_text())
            assert ref['dates']==[0,1,2] and len(d.row)==ref['pairs'] and len(d.length)==ref['anchors']
            assert r.evaluate(self.net[0],examples(d))==ref['affinity']
        full=[];short=[]
        # study.ensemble computes a single set of control anchors and shares it across seeds.
        for seed,branch in study.ensemble(self.b,a,d,self.net):
            full.append(branch['specific'])
            short.append(branch['recent'])
        assert len(full)==len(short)==len(SEEDS)
        counts=dict(hidden=int(hide.sum()),anchors=len(d.length),pairs=len(d.row))
        vals=study.combine(full,short)
        vals.update(specific=full[0],recent=short[0])
        assert list(vals)==NAMES
        for k,x in vals.items():
            assert np.isfinite(x).all() and np.max(np.abs(x))<=.11250001
            assert not x[a[:,8]>0].any()
            active=np.logical_or.reduceat(x!=0,self.b.starts)
            counts[k]=dict(rows=int(np.count_nonzero(x)),queries=int(active.sum()),
                           eligible=int((active&(self.metric.ideal>0)).sum()))
            x.setflags(write=False)
        if horizon>=48:assert not np.any(short)
        self.transfer_counts[str(horizon)]=counts
        return vals

    def __getitem__(self,j):
        result=parent.Vintage.__getitem__(self,j)
        old=self.adjustments
        horizon=CUTS[j]
        if horizon not in self.cache:self.cache[horizon]=self.calculate(horizon)
        ds=self.cache[horizon]
        self.adjustments={k:old['repeated']+ds[k] for k in NAMES}
        self.adjustments.update(v161=old['repeated'],v150=old['v150'],intermittent=old['intermittent'])
        assert list(self.adjustments)==BRANCHES
        return result

def source():
    frame=original.source()
    keys=['day','query_index','v109']
    observed=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip',usecols=keys+CANDIDATES)
    frame=frame.merge(observed,on=keys,validate='1:1')
    assert len(frame)==31292 and frame.query_index.is_unique
    return frame

def verify(name,table,keys):
    other=read(original.OUT,name).sort_values(keys).reset_index(drop=True)
    actual=table[table.model.isin(original.NAMES)].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual,other,check_exact=False,rtol=0,atol=2e-13,check_dtype=False)
    print('seed 16801 verified',name,len(other),flush=True)

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    net=train()
    src=source()
    raw=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    model=SlateNet(len(raw.names)+18)
    model.load_state_dict(torch.load(model_dir/'late.pt',map_location='cpu',weights_only=True))
    prior=read(stress79.previous_stress.OUT)
    reference=read(V118)
    lock=json.loads((V118/'recipe.json').read_text())
    plan=json.loads((parent.OUT/'recipe.json').read_text())
    v171=json.loads((original.OUT/'recipe.json').read_text())
    shares=np.array(lock['shares'])
    assert lock['masks']==plan['masks']==v171['masks']==REPS==12
    assert lock['cutoffs']==plan['cutoffs']==v171['cutoffs']==list(CUTS)
    assert plan['shares']==lock['shares']==v171['shares']
    for path,value in v171['source_sha256'].items():assert digest(ROOT/path)==value,path
    frames={};samples=[];coverage={};masks={}
    with patch.multiple(stress131,BRANCHES=BRANCHES),patch.multiple(previous,NAMES=NAMES,BRANCHES=BRANCHES):
        for day in DAYS:
            assert fitted(day)==plan['coefficients'][str(day)]
            feed=Transfer(raw,model,u.prior_rows)
            feed.net=net
            daily,reps=stress131.replay(day,src,feed,shares,prior,lock,reference)
            assert feed.vintage_counts==plan['coverage'][str(day)]['cutoffs']
            assert feed.calls==[0]+list(CUTS)*REPS
            assert len(feed.masks)==REPS+1 and len({m['digest'] for m in feed.masks})==REPS+1
            assert feed.pristine==hashlib.sha256(feed.a[:,8].tobytes()).hexdigest()
            for horizon,obs in feed.transfer_counts.items():
                ref=v171['coverage'][str(day)]['cutoffs'][horizon]
                assert ref=={k:obs[k] for k in ref}
            coverage[str(day)]=dict(cutoffs=feed.transfer_counts,passes=len(feed.calls))
            masks[str(day)]=feed.masks
            for scenario,x in daily.items():frames.setdefault(scenario,[]).append(x)
            samples.extend(reps)
            del feed
        assert masks==json.loads((parent.OUT/'masks.json').read_text())==json.loads((original.OUT/'masks.json').read_text())
        summary,direct=previous.summarize(frames)
        daily,pooled=previous.paired(samples,summary)
    OUT.mkdir(parents=True,exist_ok=True)
    for name,table,keys in [
            ('summary',summary,['scenario','period','model','ref']),
            ('actions',direct,['scenario','period','model','reference']),
            ('replicates',daily,['day','rep','model']),
            ('pooled_masks',pooled,['rep','model'])]:
        verify(name,table,keys)
        table.to_csv(OUT/(name+'.csv'),index=False)
    write(OUT/'masks.json',masks)
    paths=['v172/stress.py','v172/seeds.py','v169/seeds.py',*v171['source_sha256']]
    write(OUT/'recipe.json',dict(masks=REPS,shares=shares.tolist(),cutoffs=list(CUTS),seeds=SEEDS,
          models=CANDIDATES,controls=original.NAMES,refs=REFS,coefficients=plan['coefficients'],coverage=coverage,
          training_days=[0,1,2],parameters_per_net=sum(p.numel() for p in net[0].parameters()),
          checks='Refit all seven networks once on D0-D2. Verify original per-query NDCG. Hide item counts before forming pairs. Use each per-day horizon cache for all prior-search masks. One control-anchor set per horizon. Match V171 seed 16801 on all scenarios, action components and per-mask results.',
          source_sha256={p:digest(ROOT/p) for p in paths},
          peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print(summary.query("scenario=='test_mix' and period=='late'").to_string(index=False))
    print(direct.query("scenario=='test_mix' and period=='late'").to_string(index=False))

if __name__=='__main__':main()
