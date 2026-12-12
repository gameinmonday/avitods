"""Stress V171 residual affinity on masked V161 predictions."""
import resource
import hashlib
from v168 import stress as previous
from v168.stress import (parent,read,CUTS,DAYS,REPS,ROOT,V118,model_dir,stress79,u,tiny,train,
    SlateNet,torch,write,pd,json,np,patch,digest,stress131,fitted,examples,evaluate)
from v171.contrast import contrast,pairs,OUT as trial,OLD
OUT=ROOT/'results_v171/stress'
NAMES=['specific','recent']
REFS=previous.REFS
BRANCHES=[*NAMES,*REFS,'v146','intermittent']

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
            ref=json.loads((OLD/f'coverage_{self.day}.json').read_text())
            assert ref['dates']==[0,1,2] and len(d.row)==ref['pairs'] and len(d.length)==ref['anchors']
            assert evaluate(self.net,examples(d))==ref['affinity']
        result=contrast(self.b,a,self.net,d)
        counts=dict(hidden=int(hide.sum()),anchors=len(d.length),pairs=len(d.row))
        vals={name:result[name] for name in NAMES}
        available=np.logical_or.reduceat(a[:,8]>0,self.b.starts)
        for k,x in vals.items():
            assert np.isfinite(x).all() and np.max(np.abs(x))<=.11250001
            assert not x[a[:,8]>0].any()
            active=np.logical_or.reduceat(x!=0,self.b.starts)
            assert not np.any(active&~available)
            counts[k]=dict(rows=int(np.count_nonzero(x)),queries=int(active.sum()),
                           eligible=int((active&(self.metric.ideal>0)).sum()))
            x.setflags(write=False)
        if horizon>=48:assert not np.any(vals['recent'])
        self.transfer_counts[str(horizon)]=counts
        return vals

def source():
    frame=parent.source().rename(columns={'repeated':'v161'})
    keys=['day','query_index','v109']
    observed=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip',usecols=keys+NAMES)
    frame=frame.merge(observed,on=keys,validate='1:1')
    assert len(frame)==31292 and frame.query_index.is_unique
    return frame

def main():
    torch.set_num_threads(1)
    net=train()
    src=source()
    raw=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    model=SlateNet(len(raw.names)+18)
    model.load_state_dict(torch.load(model_dir/'late.pt',map_location='cpu',weights_only=True))
    prior=read(stress79.previous_stress.OUT)
    reference=read(V118)
    lock=json.loads((V118/'recipe.json').read_text())
    plan=json.loads((parent.OUT/'recipe.json').read_text())
    v168=json.loads((previous.OUT/'recipe.json').read_text())
    shares=np.array(lock['shares'])
    assert lock['masks']==plan['masks']==v168['masks']==REPS==12
    assert lock['cutoffs']==plan['cutoffs']==v168['cutoffs']==list(CUTS)
    assert plan['shares']==lock['shares']==v168['shares']
    for path,value in v168['source_sha256'].items():assert digest(ROOT/path)==value,path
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
                ref=v168['coverage'][str(day)]['cutoffs'][horizon]
                for key in ['hidden','anchors','pairs']:assert ref[key]==obs[key]
            coverage[str(day)]=dict(cutoffs=feed.transfer_counts,passes=len(feed.calls))
            masks[str(day)]=feed.masks
            for scenario,x in daily.items():frames.setdefault(scenario,[]).append(x)
            samples.extend(reps)
            del feed
        assert masks==json.loads((parent.OUT/'masks.json').read_text())==json.loads((previous.OUT/'masks.json').read_text())
        summary,direct=previous.summarize(frames)
        daily,pooled=previous.paired(samples,summary)
    OUT.mkdir(parents=True,exist_ok=True)
    for name,table in [('summary',summary),('actions',direct),('replicates',daily),('pooled_masks',pooled)]:
        table.to_csv(OUT/(name+'.csv'),index=False)
    write(OUT/'masks.json',masks)
    paths=['v171/stress.py','v171/contrast.py',*v168['source_sha256']]
    write(OUT/'recipe.json',dict(masks=REPS,shares=shares.tolist(),cutoffs=list(CUTS),
          models=NAMES,refs=REFS,coefficients=plan['coefficients'],coverage=coverage,
          training_days=[0,1,2],parameters=sum(p.numel() for p in net.parameters()),
          checks='Refit V168 on D0-D2. Verify original losses and per-query NDCG. Hide item counts before forming pairs and generating control anchors. Cache only per day and horizon. Verify V168 input pair counts and V161 mask-by-mask impacts.',
          source_sha256={p:digest(ROOT/p) for p in paths},
          peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print(summary.query("scenario=='test_mix' and period=='late'").to_string(index=False))
    print(direct.query("scenario=='test_mix' and period=='late'").to_string(index=False))

if __name__=='__main__':main()
