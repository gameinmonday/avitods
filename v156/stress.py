"""V156 reduce compared with V150 both and V146 separate, under identical V118 masks."""
import resource
import hashlib
from v150 import stress as parent
from v150.stress import (Intent,read,CUTS,DAYS,REPS,ROOT,V118,model_dir,stress79,u,tiny,
                         SlateNet,torch,write,pd,json,np,patch,digest,stress131,fitted)
from v156.reprice import changes,OUT as trial,PREV,HISTORY
OUT=ROOT/'results_v156/stress'
NAMES=['reduce']
REFS=['v150','v146']
BRANCHES=[*NAMES,*REFS,'intermittent']

class Reprice(Intent):
    def setup(self,b,a):
        self.day=str(b.d.name)
        assert HISTORY[self.day]==[0,1,2]
        flags=np.load(PREV/'train.npy',mmap_mode='r')[b.d.rows]
        flags.flags.writeable=False
        self.flags=flags
        self.edited=(flags&6)==6
        self.cut=((flags&16)!=0)&((flags&2)==0)
        assert not np.any(self.edited&self.cut)
        archive=json.loads((PREV/'coverage_train.json').read_text())[self.day]
        assert int((flags!=0).sum())==archive['known']
        assert int(((flags&4)!=0).sum())==archive['repriced']
        assert int(self.edited.sum())==archive['edited']-archive['same_price_edit']
        self.reprice_counts={}
        self.snapshot=hashlib.sha256(flags.tobytes()).hexdigest()
        self.calls=[]
        self.masks=[]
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
        # V150 was recomputed by Intent with the same mask and censored views.
        horizon=CUTS[j]
        hide=(self.a[:,8]>0)&(self.a[:,10]<horizon)
        a=self.a.copy()
        a[hide,8]=0
        delta=changes(a,self.flags)['reduce']
        seen=(self.a[:,8]>0)&~hide
        expected=np.where(self.edited,np.where(seen,-.08,-.16),np.where(self.cut,-.05,0.))
        np.testing.assert_array_equal(delta,expected)
        if not horizon:np.testing.assert_array_equal(delta,changes(self.a,self.flags)['reduce'])
        active=delta!=0
        counts=dict(rows=int(active.sum()),queries=int(np.logical_or.reduceat(active,self.b.starts).sum()),
                price_cut_only=int(self.cut.sum()),edited_and_repriced=int(self.edited.sum()),
                censored_rows=int(hide.sum()),new_full_penalty=int((self.edited&hide).sum()),
                half_penalty=int((self.edited&seen).sum()),full_penalty=int((self.edited&~seen).sum()))
        assert self.reprice_counts.setdefault(str(horizon),counts)==counts
        self.calls.append(horizon)
        self.adjustments=dict(reduce=old['both']+delta,v150=old['both'],v146=old['v146'],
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
    daily=data[data.model=='reduce'].set_index(keys)[['model','n','vs_v109']].copy()
    for k in REFS:daily['vs_'+k]=dr['reduce']-dr[k]
    daily=daily.reset_index()
    rows=[]
    for i,g in daily.groupby('rep'):
        assert set(g.day)==set(DAYS) and len(g)==len(DAYS)
        rows.append(dict(model='reduce',rep=i,n=g.n.sum(),
                    **{'vs_'+r:np.average(g['vs_'+r],weights=g.n) for r in REFS}))
    masks=pd.DataFrame(rows)
    assert len(masks)==REPS
    for r in summary.query("scenario=='test_mix' and period=='late'").itertuples():
        gain=masks['vs_'+r.ref]
        np.testing.assert_allclose(gain.mean(),r.delta,rtol=0,atol=2e-15)
        print(r.ref,'masks won',int((gain>0).sum()),'range',gain.min(),gain.max(),flush=True)
    return daily,masks

def main():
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
            feed=Reprice(raw,model,u.prior_rows)
            daily,reps=stress131.replay(day,src,feed,shares,prior,lock,reference)
            assert feed.coverage==plan['coverage'][str(day)]
            assert feed.calls==[0]+list(CUTS)*REPS
            assert len(feed.masks)==REPS+1 and len({m['digest'] for m in feed.masks})==REPS+1
            assert feed.snapshot==hashlib.sha256(feed.flags.tobytes()).hexdigest()
            coverage[str(day)]=dict(archive_dates=HISTORY[str(day)],flags_sha256=feed.snapshot,
                    cutoffs=feed.reprice_counts,passes=len(feed.calls))
            masks[str(day)]=feed.masks
            for scenario,x in daily.items():frames.setdefault(scenario,[]).append(x)
            samples.extend(reps)
            del feed
    summary,direct=summarize(frames)
    daily,pooled=paired(samples,summary)
    OUT.mkdir(parents=True,exist_ok=True)
    for name,table in [('summary',summary),('actions',direct),('replicates',daily),('pooled_masks',pooled)]:
        table.to_csv(OUT/(name+'.csv'),index=False)
    write(OUT/'masks.json',masks)
    paths=['v156/stress.py','v156/reprice.py','v155/refresh.py',*plan['source_sha256']]
    write(OUT/'recipe.json',dict(masks=REPS,shares=shares.tolist(),cutoffs=list(CUTS),
          models=NAMES,refs=REFS,coefficients=plan['coefficients'],coverage=coverage,
          checks='Independently reconstruct the 24 prior-search masks. Keep V155 day 0-2 snapshots fixed. Recompute V156 with the view count censored before each correction. Verify full per-query NDCG, V118 counts, V146 and V150 replicate gains, aggregate scores, direct components and weighted horizons.',
          source_sha256={p:digest(ROOT/p) for p in paths},
          archive_sha256=digest(PREV/'train.npy'),peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print(summary.query("scenario=='test_mix' and period=='late'").to_string(index=False))
    print(direct.query("scenario=='test_mix' and period=='late'").to_string(index=False))

if __name__=='__main__':main()
