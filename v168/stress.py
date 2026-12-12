"""V168 transfer against V161 under 12 paired masks on each of D3 and D4."""
import resource
import hashlib
from v161 import stress as parent
from v161.stress import (Vintage,read,CUTS,DAYS,REPS,ROOT,V118,model_dir,stress79,u,tiny,
                         SlateNet,torch,write,pd,json,np,patch,digest,stress131,fitted)
from v168.recover import OUT as trial,examples,pairs,fit,transfers,evaluate
from v138.cache import dataset
OUT=ROOT/'results_v168/stress'
NAMES=['affinity','recent']
REFS=['v161','v150']
# The attribution code processes predictions in pairs. Keep a sixth archived branch.
BRANCHES=[*NAMES,*REFS,'v146','intermittent']
def train():
    history=[]
    for day in range(3):
        b,a,_=dataset(day)
        d=pairs(b,a)
        assert len(d.row)==json.loads((trial/f'coverage_{day}.json').read_text())['pairs']
        history.append(examples(d))
        del b,a,d
    net=fit(history,False)
    print('frozen model',sum(p.numel() for p in net.parameters()),'parameters',flush=True)
    return net

class Transfer(Vintage):
    def setup(self,b,a):
        self.cache={}
        self.transfer_counts={}
        return super().setup(b,a)

    def calculate(self,horizon):
        a=self.a.copy()
        hide=(a[:,8]>0)&(a[:,10]<horizon)
        a[hide,8]=0.
        d=pairs(self.b,a)
        assert not hide[d.source].any()
        assert np.all(a[d.source,8]>0) and np.all(a[d.source,10]>=horizon)
        np.testing.assert_array_equal(d.viewed,a[d.row,8]>0)
        if horizon==0:
            ref=json.loads((trial/f'coverage_{self.day}.json').read_text())
            assert ref['dates']==[0,1,2] and len(d.row)==ref['pairs'] and len(d.length)==ref['anchors']
            assert evaluate(self.net,examples(d))==ref['affinity']
        affinity,recent=transfers(self.net,a,d)
        counts=dict(hidden=int(hide.sum()),anchors=len(d.length),pairs=len(d.row))
        vals=dict(affinity=affinity,recent=recent)
        for k,x in vals.items():
            assert np.isfinite(x).all() and np.max(np.abs(x))<=.11250001
            assert not x[a[:,8]>0].any()
            active=np.logical_or.reduceat(x!=0,self.b.starts)
            counts[k]=dict(rows=int(np.count_nonzero(x)),queries=int(active.sum()),
                           eligible=int((active&(self.metric.ideal>0)).sum()))
            x.setflags(write=False)
        if horizon>=48:assert not np.any(recent)
        self.transfer_counts[str(horizon)]=counts
        return vals

    def __getitem__(self,j):
        result=super().__getitem__(j)
        old=self.adjustments
        horizon=CUTS[j]
        if horizon not in self.cache:self.cache[horizon]=self.calculate(horizon)
        ds=self.cache[horizon]
        self.adjustments={k:old['repeated']+ds[k] for k in NAMES}
        self.adjustments.update(v161=old['repeated'],v150=old['v150'],
                              v146=old['v146'],intermittent=old['intermittent'])
        assert list(self.adjustments)==BRANCHES
        return result

def source():
    frame=parent.source().rename(columns={'repeated':'v161'})
    keys=['day','query_index','v109']
    observed=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip',usecols=keys+NAMES)
    frame=frame.merge(observed,on=keys,validate='1:1')
    assert len(frame)==31292 and frame.query_index.is_unique
    return frame

def summarize(frames):
    old=read(parent.OUT).query("model=='repeated' and ref=='v150'").set_index(['scenario','period'])
    act=read(parent.OUT,'actions').query("model=='repeated' and reference=='v150'").set_index(['scenario','period'])
    rows=[];actions=[]
    for scenario,(day3,day4) in frames.items():
        late=pd.concat([day3,day4],ignore_index=True)
        for period,x in [('day3',day3),('day4',day4),('late',late),('contacts',late[late.n_contacts>0])]:
            ref=old.loc[(scenario,period)]
            np.testing.assert_allclose([x.v161.mean(),x.v150.mean()],[ref.ndcg,ref.reference],atol=2e-15,rtol=0)
            def parts(model,base):
                stats={}
                for part in stress131.COMPS:
                    effect=x[model+'_'+part]-x[base+'_'+part]
                    stats[part]=effect.mean() if part.endswith('_gain') else effect.sum()
                return stats
            for k,v in parts('v161','v150').items():
                np.testing.assert_allclose(v,act.loc[(scenario,period),k],atol=2e-13 if k.endswith('slots') else 2e-15,rtol=0)
            for r in stress79.compare(x,scenario,period,NAMES,REFS):
                stats=parts(r['model'],r['ref'])
                np.testing.assert_allclose(stats['open_gain']+stats['contact_gain'],r['delta'],atol=2e-15,rtol=0)
                rows.append(r)
                actions.append(dict(scenario=scenario,period=period,model=r['model'],reference=r['ref'],n=len(x),**stats))
    return pd.DataFrame(rows),pd.DataFrame(actions)

def paired(samples,summary):
    keys=['day','rep']
    data=pd.DataFrame(samples)
    dr=data.pivot(index=keys,columns='model',values='vs_v109')
    assert len(dr)==REPS*len(DAYS) and dr.notna().all().all()
    v161=read(parent.OUT,'replicates').query("model=='repeated'").set_index(keys)
    np.testing.assert_allclose(dr.v161,v161.loc[dr.index,'vs_v109'],rtol=0,atol=2e-15)
    np.testing.assert_allclose(dr.v161-dr.v150,v161.loc[dr.index,'vs_v150'],rtol=0,atol=2e-15)
    daily=data[data.model.isin(NAMES)].set_index(keys)[['model','n','vs_v109']].copy()
    for k in REFS:daily['vs_'+k]=daily.vs_v109-dr.loc[daily.index,k].to_numpy()
    daily=daily.reset_index()
    rows=[]
    for (model,i),g in daily.groupby(['model','rep']):
        assert set(g.day)==set(DAYS) and len(g)==len(DAYS)
        rows.append(dict(model=model,rep=i,n=g.n.sum(),
                    **{'vs_'+r:np.average(g['vs_'+r],weights=g.n) for r in REFS}))
    masks=pd.DataFrame(rows)
    assert len(masks)==REPS*len(NAMES)
    for r in summary.query("scenario=='test_mix' and period=='late'").itertuples():
        gain=masks.loc[masks.model==r.model,'vs_'+r.ref]
        np.testing.assert_allclose(gain.mean(),r.delta,rtol=0,atol=2e-15)
        print(r.model,r.ref,'masks won',int((gain>0).sum()),'range',gain.min(),gain.max(),flush=True)
    return daily,masks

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
    shares=np.array(lock['shares'])
    assert lock['masks']==plan['masks']==REPS==12 and lock['cutoffs']==plan['cutoffs']==list(CUTS)
    assert plan['shares']==lock['shares']
    for path,value in plan['source_sha256'].items():assert digest(ROOT/path)==value,path
    frames={};samples=[];coverage={};masks={}
    with patch.multiple(stress131,BRANCHES=BRANCHES):
        for day in DAYS:
            assert fitted(day)==plan['coefficients'][str(day)]
            feed=Transfer(raw,model,u.prior_rows)
            feed.net=net
            daily,reps=stress131.replay(day,src,feed,shares,prior,lock,reference)
            assert feed.vintage_counts==plan['coverage'][str(day)]['cutoffs']
            assert feed.calls==[0]+list(CUTS)*REPS
            assert len(feed.masks)==REPS+1 and len({m['digest'] for m in feed.masks})==REPS+1
            assert feed.pristine==hashlib.sha256(feed.a[:,8].tobytes()).hexdigest()
            rows=[feed.transfer_counts[str(h)]['anchors'] for h in CUTS]
            assert all(r>=s for r,s in zip(rows,rows[1:]))
            coverage[str(day)]=dict(cutoffs=feed.transfer_counts,passes=len(feed.calls))
            masks[str(day)]=feed.masks
            for scenario,x in daily.items():frames.setdefault(scenario,[]).append(x)
            samples.extend(reps)
            del feed
    archived=parent.OUT/'masks.json'
    assert masks==json.loads(archived.read_text())
    summary,direct=summarize(frames)
    daily,pooled=paired(samples,summary)
    OUT.mkdir(parents=True,exist_ok=True)
    for name,table in [('summary',summary),('actions',direct),('replicates',daily),('pooled_masks',pooled)]:
        table.to_csv(OUT/(name+'.csv'),index=False)
    write(OUT/'masks.json',masks)
    paths=['v168/stress.py','v168/recover.py','v138/cache.py','v31/intent.py',*plan['source_sha256']]
    write(OUT/'recipe.json',dict(masks=REPS,shares=shares.tolist(),cutoffs=list(CUTS),
          models=NAMES,refs=REFS,coefficients=plan['coefficients'],coverage=coverage,
          training_days=[0,1,2],parameters=sum(p.numel() for p in net.parameters()),
          checks='Refit the nonlinear network once on D0-D2. Verify original held-out losses and per-query NDCG. Hide item counts before forming pairs and cache only within each day and censoring horizon. Verify V161 masks, scores, direct actions and per-mask impacts against V150.',
          source_sha256={p:digest(ROOT/p) for p in paths},
          peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print(summary.query("scenario=='test_mix' and period=='late'").to_string(index=False))
    print(direct.query("scenario=='test_mix' and period=='late'").to_string(index=False))

if __name__=='__main__':main()
