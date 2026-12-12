"""Stress test of V165 once on V161 repeated using V118 masks and held-fixed category counts."""
import resource
import hashlib
from v161 import stress as parent
from v161.stress import (Vintage,read,CUTS,DAYS,REPS,ROOT,V118,model_dir,stress79,u,tiny,
                         SlateNet,torch,write,pd,json,np,patch,digest,stress131,fitted)
from v165.focus import changes,OUT as trial,check
OUT=ROOT/'results_v165/stress'
NAMES=['once']
REFS=['v161','v150']
BRANCHES=[*NAMES,*REFS,'intermittent']

class Focus(Vintage):
    def setup(self,b,a):
        self.focus_counts={}
        self.single=changes(a)['once']
        return super().setup(b,a)

    def __getitem__(self,j):
        result=super().__getitem__(j)
        old=self.adjustments
        horizon=CUTS[j]
        hide=(self.a[:,8]>0)&(self.a[:,10]<horizon)
        a=self.a[:,:13].copy()
        a[hide,8]=0
        # Only the item count is censored, as in V161. Keep total/category counters unchanged.
        delta=changes(a)['once']
        lag=self.a[:,10].astype(float)
        own=self.a[:,8]
        cat=self.a[:,9]
        total=self.a[:,7]
        keep=(own==1)&(lag>=horizon)&(total>=cat)&(cat>1)&np.isfinite(self.a[:,12])
        keep&=(cat-1)/np.maximum(1,total-1)>.80
        np.testing.assert_array_equal(delta,-.10*keep)
        np.testing.assert_array_equal(delta,np.where(hide,0.,self.single))
        assert not (keep&hide).any()
        active=np.logical_or.reduceat(keep,self.b.starts)
        count=dict(rows=int(keep.sum()),queries=int(active.sum()),eligible=int((active&(self.metric.ideal>0)).sum()))
        if horizon==0:
            ref=json.loads((trial/f'coverage_{self.day}.json').read_text())['once']
            assert count==ref
        count.update(removed_penalties=int(((self.single<0)&hide).sum()),hidden_item_rows=int(hide.sum()))
        assert self.focus_counts.setdefault(str(horizon),count)==count
        self.adjustments=dict(once=old['repeated']+delta,v161=old['repeated'],v150=old['v150'],
                              intermittent=old['intermittent'])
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
    v150=read(parent.parent.OUT,'replicates').query("model=='both'").set_index(keys)
    v161=read(parent.OUT,'replicates').query("model=='repeated'").set_index(keys)
    np.testing.assert_allclose(dr.v150,v150.loc[dr.index,'vs_v109'],rtol=0,atol=2e-15)
    np.testing.assert_allclose(dr.v161-dr.v150,v161.loc[dr.index,'vs_v150'],rtol=0,atol=2e-15)
    daily=data[data.model=='once'].set_index(keys)[['model','n','vs_v109']].copy()
    for k in REFS:daily['vs_'+k]=dr['once']-dr[k]
    daily=daily.reset_index()
    rows=[]
    for i,g in daily.groupby('rep'):
        assert set(g.day)==set(DAYS) and len(g)==len(DAYS)
        rows.append(dict(model='once',rep=i,n=g.n.sum(),
                    **{'vs_'+r:np.average(g['vs_'+r],weights=g.n) for r in REFS}))
    masks=pd.DataFrame(rows)
    assert len(masks)==REPS
    for r in summary.query("scenario=='test_mix' and period=='late'").itertuples():
        gain=masks['vs_'+r.ref]
        np.testing.assert_allclose(gain.mean(),r.delta,rtol=0,atol=2e-15)
        print(r.ref,'masks won',int((gain>0).sum()),'range',gain.min(),gain.max(),flush=True)
    return daily,masks

def main():
    check()
    torch.set_num_threads(1)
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
            feed=Focus(raw,model,u.prior_rows)
            daily,reps=stress131.replay(day,src,feed,shares,prior,lock,reference)
            assert feed.vintage_counts==plan['coverage'][str(day)]['cutoffs']
            assert feed.calls==[0]+list(CUTS)*REPS
            assert len(feed.masks)==REPS+1 and len({m['digest'] for m in feed.masks})==REPS+1
            assert feed.pristine==hashlib.sha256(feed.a[:,8].tobytes()).hexdigest()
            rows=[feed.focus_counts[str(h)]['rows'] for h in CUTS]
            assert all(r>=s for r,s in zip(rows,rows[1:]))
            coverage[str(day)]=dict(cutoffs=feed.focus_counts,passes=len(feed.calls))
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
    paths=['v165/stress.py','v165/focus.py',*plan['source_sha256']]
    write(OUT/'recipe.json',dict(masks=REPS,shares=shares.tolist(),cutoffs=list(CUTS),
          models=NAMES,refs=REFS,coefficients=plan['coefficients'],coverage=coverage,
          checks='Independently reproduce V161 masks and item censoring. Recompute once after hiding item views. Category views and total counters fixed. Verify V161 scores, direct actions and per-mask impacts against V150.',
          source_sha256={p:digest(ROOT/p) for p in paths},
          peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print(summary.query("scenario=='test_mix' and period=='late'").to_string(index=False))
    print(direct.query("scenario=='test_mix' and period=='late'").to_string(index=False))

if __name__=='__main__':main()
