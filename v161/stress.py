"""V161 repeated compared with V150 both and V146 separate, under identical V118 masks."""
import resource
import hashlib
from v150 import stress as parent
from v150.stress import (Intent,read,CUTS,DAYS,REPS,ROOT,V118,model_dir,stress79,u,tiny,
                         SlateNet,torch,write,pd,json,np,patch,digest,stress131,fitted)
from v161.vintage import changes,OUT as trial,check
OUT=ROOT/'results_v161/stress'
NAMES=['repeated']
REFS=['v150','v146']
BRANCHES=[*NAMES,*REFS,'intermittent']

class Vintage(Intent):
    def setup(self,b,a):
        self.day=str(b.d.name)
        self.vintage_counts={}
        self.calls=[]
        self.masks=[]
        self.original=changes(a)['repeated']
        self.pristine=hashlib.sha256(a[:,8].tobytes()).hexdigest()
        return super().setup(b,a)

    def update(self,clock,mask):
        rep=len(self.masks)-1
        seed=u.SPEC['seed']+113*int(self.day)+max(0,rep)
        expected=np.random.default_rng(seed).random(len(mask))<(1. if rep<0 else .42)
        np.testing.assert_array_equal(mask,expected)
        self.masks.append(dict(rep=rep,seed=seed,kept=int(mask.sum()),total=len(mask),
                digest=hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()))
        if rep in (-1,3,7,11):print('day',self.day,'mask',rep,'kept',int(mask.sum()),flush=True)
        return super().update(clock,mask)

    def __getitem__(self,j):
        result=super().__getitem__(j)
        old=self.adjustments
        horizon=CUTS[j]
        hide=(self.a[:,8]>0)&(self.a[:,10]<horizon)
        a=self.a.copy()
        a[hide,8]=0
        rules=changes(a)
        delta=rules['repeated']
        np.testing.assert_array_equal(rules['established'],rules['single']+delta)
        lag=self.a[:,10].astype(float)
        age=self.a[:,2].astype(float)*24.-3.-lag
        keep=(self.a[:,8]>=2)&np.isfinite(lag)&(lag>=horizon)&(age>2160.)
        np.testing.assert_array_equal(delta,.14*keep)
        np.testing.assert_array_equal(delta,np.where(hide,0.,self.original))
        assert not (keep&hide).any()
        active=np.logical_or.reduceat(keep,self.b.starts)
        count=dict(rows=int(keep.sum()),queries=int(active.sum()),eligible=int((active&(self.metric.ideal>0)).sum()))
        if horizon==0:
            ref=json.loads((trial/f'coverage_{self.day}.json').read_text())['repeated']
            assert count==ref
        count.update(removed_bonuses=int(((self.original>0)&hide).sum()),hidden_item_rows=int(hide.sum()))
        assert self.vintage_counts.setdefault(str(horizon),count)==count
        self.calls.append(horizon)
        self.adjustments=dict(repeated=old['both']+delta,v150=old['both'],v146=old['v146'],
                              intermittent=old['intermittent'])
        assert list(self.adjustments)==BRANCHES
        return result

def source():
    frame=parent.source().rename(columns={'both':'v150'})
    keys=['day','query_index','v109']
    observed=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip',usecols=keys+NAMES)
    frame=frame.merge(observed,on=keys,validate='1:1')
    assert len(frame)==31292 and frame.query_index.is_unique
    return frame

def summarize(frames):
    old=read(parent.OUT).query("model=='both' and ref=='v146'").set_index(['scenario','period'])
    act=read(parent.OUT,'actions').query("model=='both' and reference=='v146'").set_index(['scenario','period'])
    rows=[];actions=[]
    for scenario,(day3,day4) in frames.items():
        late=pd.concat([day3,day4],ignore_index=True)
        for period,x in [('day3',day3),('day4',day4),('late',late),('contacts',late[late.n_contacts>0])]:
            ref=old.loc[(scenario,period)]
            np.testing.assert_allclose([x.v150.mean(),x.v146.mean()],[ref.ndcg,ref.reference],atol=2e-15,rtol=0)
            def parts(model,base):
                stats={}
                for part in stress131.COMPS:
                    effect=x[model+'_'+part]-x[base+'_'+part]
                    stats[part]=effect.mean() if part.endswith('_gain') else effect.sum()
                return stats
            for k,v in parts('v150','v146').items():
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
    v146=read(parent.previous.OUT,'replicates').query("model=='separate'").set_index(keys)
    v150=read(parent.OUT,'replicates').query("model=='both'").set_index(keys)
    np.testing.assert_allclose(dr.v146,v146.loc[dr.index,'vs_v109'],rtol=0,atol=2e-15)
    np.testing.assert_allclose(dr.v150-dr.v146,v150.loc[dr.index,'vs_v146'],rtol=0,atol=2e-15)
    daily=data[data.model=='repeated'].set_index(keys)[['model','n','vs_v109']].copy()
    for k in REFS:daily['vs_'+k]=dr['repeated']-dr[k]
    daily=daily.reset_index()
    rows=[]
    for i,g in daily.groupby('rep'):
        assert set(g.day)==set(DAYS) and len(g)==len(DAYS)
        rows.append(dict(model='repeated',rep=i,n=g.n.sum(),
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
            feed=Vintage(raw,model,u.prior_rows)
            daily,reps=stress131.replay(day,src,feed,shares,prior,lock,reference)
            assert feed.coverage==plan['coverage'][str(day)]
            assert feed.calls==[0]+list(CUTS)*REPS
            assert len(feed.masks)==REPS+1 and len({m['digest'] for m in feed.masks})==REPS+1
            assert feed.pristine==hashlib.sha256(feed.a[:,8].tobytes()).hexdigest()
            rows=[feed.vintage_counts[str(h)]['rows'] for h in CUTS]
            assert all(r>=s for r,s in zip(rows,rows[1:]))
            coverage[str(day)]=dict(cutoffs=feed.vintage_counts,passes=len(feed.calls))
            masks[str(day)]=feed.masks
            for scenario,x in daily.items():frames.setdefault(scenario,[]).append(x)
            samples.extend(reps)
            del feed
    archived=ROOT/'results_v156/stress/masks.json'
    if archived.exists():assert masks==json.loads(archived.read_text())
    summary,direct=summarize(frames)
    daily,pooled=paired(samples,summary)
    OUT.mkdir(parents=True,exist_ok=True)
    for name,table in [('summary',summary),('actions',direct),('replicates',daily),('pooled_masks',pooled)]:
        table.to_csv(OUT/(name+'.csv'),index=False)
    write(OUT/'masks.json',masks)
    paths=['v161/stress.py','v161/vintage.py',*plan['source_sha256']]
    write(OUT/'recipe.json',dict(masks=REPS,shares=shares.tolist(),cutoffs=list(CUTS),
          models=NAMES,refs=REFS,coefficients=plan['coefficients'],coverage=coverage,
          checks='Independently reconstruct the 24 prior-search masks. Zero hidden item view counts before applying V161 repeated. Check that surviving bonuses use finite lags above the horizon, prior age over 90 days and at least two views. Verify full per-query NDCG, V118 counts, V146 and V150 replicate gains, aggregate scores, direct components and weighted horizons.',
          source_sha256={p:digest(ROOT/p) for p in paths},
          peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print(summary.query("scenario=='test_mix' and period=='late'").to_string(index=False))
    print(direct.query("scenario=='test_mix' and period=='late'").to_string(index=False))

if __name__=='__main__':main()
