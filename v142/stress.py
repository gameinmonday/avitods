"""V142 under V118 history masks and view cutoffs. Only V142 output files are written."""
import resource
from v131 import stress as stress131
from v131.stress import (CUTS,REPS,ROOT,V118,model_dir,stress79,u,tiny,SlateNet,torch,
                         write,pd,json,np,patch,digest)
from v118.skip import adjustment
from v118.trajectory import OUT as CHAIN
from v142.trial import ROLE,CODE,OUT as trial
from v142.add import text_delta,NAMES

OUT=ROOT/'results_v142/stress'
BRANCHES=[*NAMES,'intermittent']


class Combined(stress131.Salience):
    def setup(self,b,a):
        self.role=np.load(ROLE/'train.npy',mmap_mode='r')[b.d.rows]
        self.code=np.load(CODE/'train.npy',mmap_mode='r')[b.d.rows]
        self.text_counts={}
        return super().setup(b,a)

    def __getitem__(self,j):
        self.index=j
        x=self.a.copy()
        hours=CUTS[j]
        x[(x[:,8]>0)&(x[:,10]<hours),8]=0
        h=adjustment(self.b,x,prior=self.pointers,item=self.items)
        active=h!=0
        self.reps[-1]['active'][str(hours)]=dict(rows=int(active.sum()),
                     queries=int(np.logical_or.reduceat(active,self.b.starts).sum()))
        ds=text_delta(self.b,x,self.role,self.code)
        counts={}
        for name,d in ds.items():
            assert not np.any((d!=0)&(x[:,8]>0))
            counts[name]=dict(rows=int((d!=0).sum()),queries=int(np.logical_or.reduceat(d!=0,self.b.starts).sum()),
                              overlap=int(((d!=0)&active).sum()))
        if len(self.reps)==1:
            expected=json.loads((trial/f'coverage_{self.b.d.name}.json').read_text())
            assert hours==0 and counts==expected
        self.text_counts.setdefault(str(hours),[]).append(counts)
        self.adjustments={name:h+d for name,d in ds.items()}|dict(intermittent=h)
        assert list(self.adjustments)==BRANCHES
        return self.old[j]+self.delta+h


def source():
    def read(folder):
        return pd.read_csv(folder/'per_query.csv.gz',float_precision='round_trip')
    keys=['day','query_index']
    data=read(trial)[keys+['v109']+NAMES].merge(read(CHAIN)[keys+['v109','intermittent']],
                                           on=keys+['v109'],validate='1:1')
    src=stress79.original().merge(data,on=keys,validate='1:1')
    assert len(src)==31292
    src['recent_budget']=src.intermittent
    src['retained_reference']=src.v109
    return src


def main():
    torch.set_num_threads(1)
    raw=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    model=SlateNet(len(raw.names)+18)
    model.load_state_dict(torch.load(model_dir/'late.pt',map_location='cpu',weights_only=True))
    src=source()
    prior=pd.read_csv(stress79.previous_stress.OUT/'summary.csv',float_precision='round_trip')
    reference=pd.read_csv(V118/'summary.csv',float_precision='round_trip')
    lock=json.loads((V118/'recipe.json').read_text())
    shares=np.array(lock['shares'])
    assert lock['masks']==REPS and lock['cutoffs']==list(CUTS)
    frames={};reps=[];counts={}
    rows=[];parts=[]
    # Reuse V131's attribution, replay and verification with a local list of four branches.
    with patch.multiple(stress131,NAMES=NAMES,BRANCHES=BRANCHES):
        for day in (3,4):
            feed=Combined(raw,model,u.prior_rows)
            daily,samples=stress131.replay(day,src,feed,shares,prior,lock,reference)
            for scenario,x in daily.items():
                frames.setdefault(scenario,[]).append(x)
            counts[str(day)]=feed.text_counts
            reps.extend(samples)
            del feed
        for scenario,(d3,d4) in frames.items():
            late=pd.concat([d3,d4],ignore_index=True)
            for period,x in [('day3',d3),('day4',d4),('late',late),('contacts',late[late.n_contacts>0])]:
                r,a=stress131.totals(x,scenario,period)
                rows.extend(r)
                parts.extend(a)
    summary=pd.DataFrame(rows)
    actions=pd.DataFrame(parts)
    OUT.mkdir(parents=True,exist_ok=True)
    summary.to_csv(OUT/'summary.csv',index=False)
    actions.to_csv(OUT/'actions.csv',index=False)
    pd.DataFrame(reps).to_csv(OUT/'replicates.csv',index=False)
    files=['v142/add.py','v142/trial.py','v142/stress.py','v131/stress.py','v126/stress.py','v118/skip.py',
           'v118/trajectory.py','v118/stress.py','v109/stress.py','v134/grammar.py','v140/preposition.py']
    write(OUT/'recipe.json',dict(masks=REPS,shares=shares.tolist(),cutoffs=list(CUTS),variants=BRANCHES,
        source_sha256={s:digest(ROOT/s) for s in files},text_coverage=counts,
        checks='Rebuild V109, V118 and the text filter for every mask and view cutoff. Check full score metrics per eligible query, V118 coverage and V109/V118 means under each scenario against archived results. Direct gains normalized by full IDCG. Slot changes are net counts averaged over masks.',
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print(summary[(summary.scenario=='test_mix')&(summary.period=='late')&(summary.ref!='blend99')].to_string(index=False))
    print(actions[(actions.scenario=='test_mix')&(actions.period=='late')].to_string(index=False))


if __name__=='__main__':
    main()
