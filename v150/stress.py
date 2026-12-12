"""Paired D3/D4 checks of the V150 text and rental rules under V146 history stress."""
import resource
from v146 import stress as previous
from v146.stress import (Calibrated,CUTS,DAYS,REPS,ROOT,V118,model_dir,stress79,u,tiny,
    SlateNet,torch,write,pd,json,np,patch,digest,stress131,calibration,fitted)
from v150.intent import OUT as trial,NAMES,OPAQUE,RENTAL,offsets
OUT=ROOT/'results_v150/stress'
REFS=['v146','v142']
BRANCHES=[*NAMES,*REFS,'intermittent']


class Intent(Calibrated):
    def setup(self,b,a):
        self.inputs=[np.load(path,mmap_mode='r')[b.d.rows] for path in
                     (OPAQUE/'train.npy',RENTAL/'offers.npy',RENTAL/'asks.npy')]
        self.coverage={}
        return super().setup(b,a)

    def __getitem__(self,j):
        result=super().__getitem__(j)
        # Calibrated has rebuilt V142 and V146 with this mask's prior pointers.
        d=self.adjustments
        baseline=d['separate']
        a=self.a.copy()
        a[(a[:,8]>0)&(a[:,10]<CUTS[j]),8]=0
        changes=offsets(self.b,a,*self.inputs)
        assert all(not np.any((v!=0)&(a[:,8]>0)) for v in changes.values())
        obs={k:dict(rows=int((v!=0).sum()),queries=int(np.logical_or.reduceat(v!=0,self.b.starts).sum()))
             for k,v in changes.items()}
        if len(self.reps)==1:
            assert obs==json.loads((trial/f'coverage_{self.b.d.name}.json').read_text())
        # The postprocessor reads current-slate data only, so coverage is mask invariant.
        assert self.coverage.setdefault(str(CUTS[j]),obs)==obs
        self.adjustments={k:baseline+v for k,v in changes.items()}|dict(v146=baseline,
                           v142=d['v142'],intermittent=d['intermittent'])
        assert list(self.adjustments)==BRANCHES
        return result


def read(folder,name='summary'):
    return pd.read_csv(folder/(name+'.csv'),float_precision='round_trip')


def source():
    x=previous.s.source().rename(columns={'purpose':'v142'})
    keys=['day','query_index','v109']
    for folder,cols in [(calibration,['separate']),(trial,NAMES)]:
        scores=pd.read_csv(
            folder/'per_query.csv.gz',float_precision='round_trip',usecols=keys+cols)
        x=x.merge(scores,on=keys,validate='1:1')
    assert len(x)==31292
    return x.rename(columns={'separate':'v146'})


def totals(x,scenario,period,old):
    ref=old.loc[(scenario,period)]
    np.testing.assert_allclose([x.v146.mean(),x.v142.mean()],[ref.ndcg,ref.reference],atol=2e-15,rtol=0)
    rows=stress79.compare(x,scenario,period,NAMES,REFS)
    actions=[]
    for r in rows:
        k=r['model'];base=r['ref']
        stats={}
        for part in stress131.COMPS:
            effect=x[k+'_'+part]-x[base+'_'+part]
            stats[part]=effect.mean() if part.endswith('_gain') else effect.sum()
        np.testing.assert_allclose(stats['open_gain']+stats['contact_gain'],r['delta'],atol=2e-15,rtol=0)
        actions.append(dict(scenario=scenario,period=period,model=k,reference=base,n=len(x),**stats))
    return rows,actions


def paired(records,summary):
    data=pd.DataFrame(records)
    keys=['day','rep']
    verified=read(previous.OUT,'replicates').query("model=='separate'").set_index(keys)
    for ref in REFS:
        series=data[data.model==ref].set_index(keys).vs_v109
        prior=verified.vs_v109 if ref=='v146' else verified.vs_v109-verified.vs_v142
        np.testing.assert_allclose(series,prior.reindex(series.index),rtol=0,atol=2e-15)
        data['vs_'+ref]=data.vs_v109-series.reindex(pd.MultiIndex.from_frame(data[keys])).to_numpy()
    data=data.loc[data.model.isin(NAMES),keys+['model','n','vs_v146','vs_v142']]
    rows=[]
    for (k,rep),g in data.groupby(['model','rep']):
        assert set(g.day)==set(DAYS)
        rows.append(dict(model=k,rep=rep,n=g.n.sum(),**{'vs_'+r:np.average(g['vs_'+r],weights=g.n) for r in REFS}))
    pooled=pd.DataFrame(rows)
    for r in summary.query("period=='late' and scenario=='test_mix'").itertuples():
        gains=pooled.loc[pooled.model==r.model,'vs_'+r.ref]
        assert len(gains)==REPS
        np.testing.assert_allclose(gains.mean(),r.delta,rtol=0,atol=2e-15)
        print(r.model,r.ref,'masks won',int((gains>0).sum()),'range',gains.min(),gains.max())
    return data,pooled


def main():
    torch.set_num_threads(1)
    src=source()
    raw=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    model=SlateNet(len(raw.names)+18)
    model.load_state_dict(torch.load(model_dir/'late.pt',map_location='cpu',weights_only=True))
    prior=read(stress79.previous_stress.OUT)
    reference=read(V118)
    old=read(previous.OUT).query("model=='separate' and ref=='v142'").set_index(['scenario','period'])
    lock=json.loads((V118/'recipe.json').read_text())
    calibration_plan=json.loads((previous.OUT/'recipe.json').read_text())
    shares=np.array(lock['shares'])
    assert lock['masks']==REPS and lock['cutoffs']==list(CUTS)
    assert calibration_plan['shares']==lock['shares']
    frames={};samples=[];coverage={}
    with patch.multiple(stress131,BRANCHES=BRANCHES):
        for day in DAYS:
            assert fitted(day)==calibration_plan['coefficients'][str(day)]
            feed=Intent(raw,model,u.prior_rows)
            daily,reps=stress131.replay(day,src,feed,shares,prior,lock,reference)
            coverage[str(day)]=feed.coverage
            for scenario,x in daily.items():frames.setdefault(scenario,[]).append(x)
            samples.extend(reps)
            del feed
    rows=[];actions=[]
    for scenario,(d3,d4) in frames.items():
        late=pd.concat([d3,d4],ignore_index=True)
        for period,x in [('day3',d3),('day4',d4),('late',late),('contacts',late[late.n_contacts>0])]:
            r,a=totals(x,scenario,period,old)
            rows.extend(r);actions.extend(a)
    summary=pd.DataFrame(rows)
    direct=pd.DataFrame(actions)
    data,pooled=paired(samples,summary)
    OUT.mkdir(parents=True,exist_ok=True)
    for k,frame in [('summary',summary),('actions',direct),('replicates',data),('pooled_masks',pooled)]:
        frame.to_csv(OUT/(k+'.csv'),index=False)
    paths=['v150/stress.py','v150/intent.py','v149/opaque.py','v148/rental.py','v146/fit.py',
           'v146/stress.py','v142/stress.py','v131/stress.py','v126/stress.py','v118/stress.py','v109/stress.py']
    write(OUT/'recipe.json',dict(masks=REPS,shares=shares.tolist(),cutoffs=list(CUTS),
        coefficients=calibration_plan['coefficients'],models=NAMES,refs=REFS,coverage=coverage,
        checks='Rebuild the V146 separate baseline with frozen earlier coefficients and all V150 offsets at every horizon. Check per-query original NDCG, all 24 reference gains for both V146 and V142, scenario means and direct action attribution.',
        source_sha256={p:digest(ROOT/p) for p in paths},peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print(summary.query("scenario=='test_mix' and period=='late'").to_string(index=False))
    print(direct.query("scenario=='test_mix' and period=='late'").to_string(index=False))


if __name__=='__main__':
    main()
