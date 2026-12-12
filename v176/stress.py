"""Recompute the V176 contact veto after every masked V161 ranking is available."""
import resource
import hashlib
from v168 import stress as previous
from v168.stress import (parent,read,CUTS,DAYS,REPS,ROOT,V118,model_dir,stress79,u,tiny,
    SlateNet,torch,write,pd,json,np,patch,digest,stress131,fitted,train)
from v171 import stress as original
from v176.guard import guard,heads,NAMES as CANDIDATES,OUT as trial

OUT=ROOT/'results_v176/stress'
NAMES=CANDIDATES+original.NAMES
REFS=['v161','v150']
BRANCHES=[*NAMES,*REFS,'intermittent']

class Guarded(stress131.Attribution):
    """The V109 reference is constructed here. The masked V161 ranking varies by mask."""
    def __radd__(self,v67):
        f=self.feed
        w=v67+(f.old[f.index]+f.delta)
        d=f.adjustments
        base=w+d['v161']
        specific=f.cache[CUTS[f.index]]['specific']
        proposed=base+specific
        results=guard(f.b,base,proposed,f.heads)
        assert list(results)==CANDIDATES
        active={k:v!=base for k,v in results.items()}
        assert not (active['strict']&~active['majority']).any()
        assert not (active['majority']&~active['rescue']).any()
        counts={k:int(np.logical_or.reduceat(rows,f.b.starts).sum()) for k,rows in active.items()}
        if not f.votes:assert counts==json.loads((trial/f'coverage_{f.day}.json').read_text())
        f.votes.append(dict(day=int(f.day),rep=len(f.masks)-2,cutoff=CUTS[f.index],**counts))
        # Apply the original V171 correction to an entire accepted query, preserving
        # the same floating-point addition order for the V171 comparison branch.
        for k,v in results.items():
            accept=np.repeat(np.logical_or.reduceat(active[k],f.b.starts),f.b.sizes)
            np.testing.assert_array_equal(v,np.where(accept,proposed,base))
            d[k]=np.where(accept,d['specific'],d['v161'])
        return super().__radd__(v67)

class Transfer(original.Transfer):
    def setup(self,b,a):
        self.heads=heads(b)
        self.heads.setflags(write=False)
        self.votes=[]
        primary,_,extra=super().setup(b,a)
        return primary,Guarded(self),extra

def source():
    frame=original.source().rename(columns={'majority':'archived_majority','strict':'archived_strict'})
    keys=['day','query_index','v109']
    observed=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip',usecols=keys+CANDIDATES)
    frame=frame.merge(observed,on=keys,validate='1:1')
    assert len(frame)==31292 and frame.query_index.is_unique
    assert set(BRANCHES).issubset(frame.columns)
    expected=observed.set_index('query_index').loc[frame.query_index,CANDIDATES]
    np.testing.assert_array_equal(frame[CANDIDATES].to_numpy(),expected.to_numpy())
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
    frames={};samples=[];coverage={};masks={};votes=[]
    with patch.multiple(stress131,BRANCHES=BRANCHES),patch.multiple(previous,NAMES=original.NAMES,BRANCHES=original.BRANCHES):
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
            assert len(feed.votes)==1+len(CUTS)*REPS
            votes.extend(feed.votes)
            coverage[str(day)]=dict(cutoffs=feed.transfer_counts,passes=len(feed.calls))
            masks[str(day)]=feed.masks
            for scenario,x in daily.items():frames.setdefault(scenario,[]).append(x)
            samples.extend(reps)
            del feed
        assert masks==json.loads((parent.OUT/'masks.json').read_text())==json.loads((original.OUT/'masks.json').read_text())
        previous.NAMES=NAMES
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
    pd.DataFrame(votes).to_csv(OUT/'votes.csv',index=False)
    write(OUT/'masks.json',masks)
    paths=['v176/stress.py','v176/guard.py','v70/consensus.py',*v171['source_sha256']]
    write(OUT/'recipe.json',dict(masks=REPS,shares=shares.tolist(),cutoffs=list(CUTS),
          models=CANDIDATES,controls=original.NAMES,refs=REFS,coefficients=plan['coefficients'],coverage=coverage,
          training_days=[0,1,2],parameters=sum(p.numel() for p in net.parameters()),
          checks='V171 specific rebuilt after item censoring. Apply V176 guard at every mask/horizon to the current V161 ranking. V6 heads fixed. Validate all original per-query scores and vote counts, then V171 scores, actions and mask-by-mask results.',
          source_sha256={p:digest(ROOT/p) for p in paths},
          peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print(summary.query("scenario=='test_mix' and period=='late'").to_string(index=False))
    print(direct.query("scenario=='test_mix' and period=='late'").to_string(index=False))

if __name__=='__main__':main()
