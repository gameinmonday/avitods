"""Frozen forward V146 and a separately labelled retrospective sensitivity check under V142 stress."""
import resource
from v142 import stress as s
from v142.stress import (CUTS,REPS,ROOT,V118,model_dir,stress79,u,tiny,SlateNet,torch,
                        write,pd,json,np,patch,digest,stress131)
from v138.cache import dataset
from v146.fit import OUT as calibration,SPEC,anchor,PreparedNDCG

OUT=ROOT/'results_v146/stress'
NAMES=['separate','fixed']
BRANCHES=[*NAMES,'v142','intermittent']
DAYS=(3,4)
# These are changes to V142, which already deducts .14 only on purpose mentions.
FIXED=(-.30,-.14)


def fitted(day):
    row=json.loads((calibration/f'fit_{day}.json').read_text())['separate']
    assert row['dates']==SPEC['schedule'][str(day)]==list(range(day-1))
    assert len(row['coefficient'])==2
    return row


class Calibrated(s.Combined):
    def setup(self,b,a):
        self.beta=fitted(int(b.d.name))['coefficient']
        return super().setup(b,a)

    def __getitem__(self,j):
        result=super().__getitem__(j)
        edits=self.adjustments
        baseline=edits['purpose']
        h=edits['intermittent']
        # Rebuild the feature columns independently from censored pre-show views.
        eligible=(self.role==2)&np.repeat(np.logical_or.reduceat(self.role==1,self.b.starts),self.b.sizes)
        censor=(self.a[:,8]>0)&(self.a[:,10]<CUTS[j])
        eligible &= (self.a[:,8]==0)|censor
        purpose=eligible&(self.code>=2)
        other=eligible&(self.code==1)
        np.testing.assert_array_equal(baseline,h-.14*purpose)
        np.testing.assert_array_equal(edits['licensed'],baseline-.14*other)
        def apply(beta):
            return baseline+np.where(purpose,beta[0],np.where(other,beta[1],0.))
        self.adjustments=dict(separate=apply(self.beta),fixed=apply(FIXED),v142=baseline,intermittent=h)
        assert list(self.adjustments)==BRANCHES
        return result


def source():
    frame=s.source().rename(columns={'purpose':'v142'})
    keys=['day','query_index','v109']
    original=pd.read_csv(calibration/'per_query.csv.gz',float_precision='round_trip')
    frame=frame.merge(original[keys+['separate']],on=keys,validate='1:1')
    assert len(frame)==31292
    fixed=[]
    for day in DAYS:
        b,a,z=dataset(day)
        v142,prior,role,code=anchor(b,a,z)
        eligible=(role==2)&(a[:,8]==0)&np.repeat(np.logical_or.reduceat(role==1,b.starts),b.sizes)
        # Independent fixed-rule replay from V118, no coefficients from any fit file.
        score=prior-.44*(eligible&(code>=2))-.14*(eligible&(code==1))
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=m.ideal>0
        fixed.append(pd.Series(m.per_query(score)[ok],index=m.group_ids[ok]))
    frame['fixed']=frame.query_index.map(pd.concat(fixed))
    assert frame.loc[frame.day.isin(DAYS),'fixed'].notna().all()
    return frame


def summarize(scenario,period,x,old):
    check=old.loc[(scenario,period)]
    np.testing.assert_allclose([x.v142.mean(),x.v109.mean()],[check.ndcg,check.reference],rtol=0,atol=2e-15)
    rows=stress79.compare(x,scenario,period,NAMES,['v142','v109'])
    effects=[]
    for r in rows:
        k=r['model'];ref=r['ref']
        values={}
        for c in stress131.COMPS:
            d=x[k+'_'+c]
            if ref=='v142':d=d-x['v142_'+c]
            values[c]=d.mean() if c.endswith('_gain') else d.sum()
        np.testing.assert_allclose(values['open_gain']+values['contact_gain'],r['delta'],rtol=0,atol=2e-15)
        effects.append(dict(scenario=scenario,period=period,n=len(x),model=k,reference=ref,**values))
    return rows,effects


def main():
    torch.set_num_threads(1)
    src=source()
    raw=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    model=SlateNet(len(raw.names)+18)
    model.load_state_dict(torch.load(model_dir/'late.pt',map_location='cpu',weights_only=True))
    def read(folder,name='summary'):
        return pd.read_csv(folder/(name+'.csv'),float_precision='round_trip')
    prior=read(stress79.previous_stress.OUT)
    reference=read(V118)
    old=read(s.OUT).query("model=='purpose' and ref=='v109'").set_index(['scenario','period'])
    lock=json.loads((V118/'recipe.json').read_text())
    previous=json.loads((s.OUT/'recipe.json').read_text())
    shares=np.array(lock['shares'])
    assert lock['masks']==REPS and lock['cutoffs']==list(CUTS)
    assert lock['shares']==previous['shares'] and previous['masks']==REPS
    frames={};replicates=[]
    with patch.multiple(stress131,BRANCHES=BRANCHES):
        for day in DAYS:
            feed=Calibrated(raw,model,u.prior_rows)
            daily,samples=stress131.replay(day,src,feed,shares,prior,lock,reference)
            assert feed.text_counts==previous['text_coverage'][str(day)]
            for scenario,x in daily.items():
                frames.setdefault(scenario,[]).append(x)
            replicates.extend(samples)
            del feed
    rows=[];parts=[]
    for scenario,(d3,d4) in frames.items():
        late=pd.concat([d3,d4],ignore_index=True)
        for period,x in [('day3',d3),('day4',d4),('late',late),('contacts',late[late.n_contacts>0])]:
            r,a=summarize(scenario,period,x,old)
            rows.extend(r)
            parts.extend(a)
    table=pd.DataFrame(rows)
    actions=pd.DataFrame(parts)
    reps=pd.DataFrame(replicates)
    ids=['day','rep']
    base=reps[reps.model=='v142'].set_index(ids).vs_v109
    previous_reps=read(s.OUT,'replicates').query("model=='purpose'").set_index(ids).vs_v109
    np.testing.assert_allclose(base,previous_reps.reindex(base.index),rtol=0,atol=2e-15)
    reps=reps[reps.model.isin(NAMES)].copy()
    reps['vs_v142']=reps.vs_v109-base.reindex(pd.MultiIndex.from_frame(reps[ids])).to_numpy()
    paired=[]
    for (name,r),g in reps.groupby(['model','rep']):
        assert len(g)==2
        paired.append(dict(model=name,rep=r,n=g.n.sum(),
            **{ref:np.average(g[ref],weights=g.n) for ref in ('vs_v109','vs_v142')}))
    mask=pd.DataFrame(paired)
    for r in table.query("period=='late' and scenario=='test_mix'").itertuples():
        values=mask.loc[mask.model==r.model,'vs_'+r.ref]
        np.testing.assert_allclose(values.mean(),r.delta,rtol=0,atol=2e-15)
        print(r.model,r.ref,'masks won',sum(values>0),'range',values.min(),values.max(),flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    for k,frame in [('summary',table),('actions',actions),('replicates',reps),('pooled_masks',mask)]:
        frame.to_csv(OUT/(k+'.csv'),index=False)
    paths=['v146/stress.py','v146/fit.py','v146/baseline.py','v142/add.py','v142/stress.py','v131/stress.py',
           'v126/stress.py','v118/skip.py','v118/stress.py','v109/stress.py']
    write(OUT/'recipe.json',dict(masks=REPS,shares=shares.tolist(),cutoffs=list(CUTS),
          coefficients={str(day):fitted(day) for day in DAYS},fixed_effective=[-.44,-.14],
          checks='Use frozen separate coefficients fitted to earlier mature slates. No refit on thinning. Fixed is retrospective sensitivity only. Recompute all eligibility gates at every cutoff. Verify V109 and V118 means, archived V142 means and replicate gains, original per-slate V146 and independent unmasked fixed replay.',
          source_sha256={p:digest(ROOT/p) for p in paths},peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print(table.query("period=='late' and scenario=='test_mix'").to_string(index=False))
    print(actions.query("period=='late' and scenario=='test_mix'").to_string(index=False))


if __name__=='__main__':
    main()
