"""Is V168 a reproducible effect of recovering previously viewed listings, or just one initialization?"""
from unittest.mock import patch
from v168 import recover as r
from v168.recover import ROOT,current,trial,np,pd,write,digest,against,torch,pairs,examples,fit,transfers,OUT as V168
from v164.context import PreparedNDCG
OUT=ROOT/'results_v169/seeds'
NAMES=['average','short','fade']
SEEDS=[16801,16802,16803,16804,16805,16806,16807]
SPEC=dict(primary='average',anchor='V161 repeated',source=digest(ROOT/'v168/recover.py'),seeds=SEEDS,
  hypothesis='A gain from affinity should be visible for many initializations, also when averaging score adjustments before ranking.',
  controls='7 seeds across 4 past-only folds. Full and recent averages plus an equal mean of the two. Individual seeds logged as sensitivity only. No choice among seeds.',
  gate='Require positive early, D3 with at least 3/5 parts, D4, all, late and weighted. Check actual contact and click changes. Review stability under partial history and embargo before adoption. Dates already studied.')
def ensemble(history,a,d):
    full=[];short=[]
    for seed in SEEDS:
        with patch.dict(r.SPEC,{'seed':seed}):net=fit(history,False)
        first,second=transfers(net,a,d)
        full.append(first);short.append(second)
    return np.stack(full),np.stack(short)
class Sweep:
    def __init__(self):self.past=[];self.rows=[]
    def __call__(self,b,a,z):
        day=int(b.d.name)
        base=current(b,a,z)[0]
        d=pairs(b,a)
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=m.ideal>0
        prior=m.per_query(base)[ok]
        if day==0:
            full=short=np.zeros((len(SEEDS),len(base)))
        else:
            full,short=ensemble(self.past,a,d)
        ref=pd.read_csv(V168/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[m.group_ids[ok]]
        for group,x in [('affinity',full),('recent',short)]:
            for seed,delta in zip(SEEDS,x):
                s=m.per_query(base+delta)[ok]
                if seed==SEEDS[0]:np.testing.assert_array_equal(s,ref[group].to_numpy())
                self.rows.append(dict(day=day,seed=seed,setting=group,n=len(s),ndcg=s.mean(),delta=(s-prior).mean()))
        if day<3:self.past.append(examples(d))
        left=full.mean(0);right=short.mean(0)
        print(day,'done',flush=True)
        return dict(average=base+left,short=base+right,fade=base+.5*(left+right))
if __name__=='__main__':
    torch.set_num_threads(1)
    sweep=Sweep()
    trial('v169/seeds.py',SPEC,OUT,sweep,NAMES)
    against(OUT,NAMES)
    f=pd.DataFrame(sweep.rows)
    f.to_csv(OUT/'seed_by_day.csv',index=False)
    s=[]
    for (group,seed),g in f.groupby(['setting','seed']):
        late=g[g.day>=3]
        s.append(dict(setting=group,seed=seed,delta=np.average(g.delta,weights=g.n),late=np.average(late.delta,weights=late.n),
                    positive_days=int((g.delta>0).sum())))
    t=pd.DataFrame(s)
    t.to_csv(OUT/'stability.csv',index=False)
    print(t.to_string(index=False))
