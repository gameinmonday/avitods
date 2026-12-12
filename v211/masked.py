"""Reapply profile terms after each V209 masking intervention. The V207 control is frozen."""
import sys
from v211.profiles import OUT,V209,NAMES,ALL,ordered,history,offsets,candidates,np,pd,write,digest,ROOT
from v209.checks import pipeline as previous
from v200.evaluate import sample,scenarios,report
DEST=OUT.parent/'checks'
def factory(b,a,key,ix,small):
    make=previous(b,a,key,ix,small)
    # The V200 item history intervention changes item-specific view counts, not
    # the aggregated category fields. New profile terms use only 0,9,12,13.
    fixed=offsets(small,a[ix])
    h=1 if key=='gap' else 3
    fixed['history']=history(b,a,h,key=='gap')[ix]
    def run(base,horizon):
        results=make(base,horizon)
        v209=ordered(small,results['v201'],results['joint'])
        result=candidates(small,v209,fixed)
        for k in NAMES:
            np.testing.assert_array_equal(result[k]>-10,results['joint']>-10)
        return result
    return run
def check(key,raw):
    current,rep=scenarios(raw['v209'])
    folder=V209.parent/'checks'
    table=pd.read_csv(folder/f'{key}.csv',dtype={'scenario':str}).query('model=="joint" and ref=="v201"').set_index('scenario')
    original=pd.read_csv(folder/f'{key}_masks.csv').query('model=="joint" and ref=="v201"').sort_values('rep')
    np.testing.assert_allclose(rep[:,:,0].mean(1),original.ndcg,rtol=0,atol=2e-15)
    for k,t in current.items():assert abs(t[:,0].mean()-table.at[k,'ndcg'])<1e-14,k
    for k in NAMES:
        np.testing.assert_array_equal(raw[k][:,:,2:],raw['v209'][:,:,2:])
def evaluate(keys):
    DEST.mkdir(exist_ok=True,parents=True)
    draws={};ids={}
    def emit(tag,subset):
        res,rep=report(draws,ids,NAMES,subset)
        t=pd.DataFrame(res).rename(columns={'v183':'v209'})
        v=pd.DataFrame(rep).rename(columns={'v183':'v209'})
        t.to_csv(DEST/f'{tag}.csv',index=False)
        v.to_csv(DEST/f'{tag}_masks.csv',index=False)
        tab=t[t.scenario=='test_mix'].set_index('model')
        np.testing.assert_allclose(v.groupby('model').delta.mean().loc[NAMES],tab.loc[NAMES].delta,atol=1.e-14,rtol=0)
        print(tag,tab[['ndcg','delta','low95','high95','weighted','contact_delta']].round(7).to_string(),
              v.assign(win=v.delta>0).groupby('model').win.sum().to_dict(),flush=True)
    for key in keys:
        raw,idx=sample(key,factory,OUT,ALL)
        check(key,raw)
        raw['v183']=raw.pop('v209')
        draws[key]=raw
        ids[key]=idx
        emit(key,[key])
    if 'd3' in keys and 'd4' in keys:emit('late',['d3','d4'])
    write(DEST/'recipe.json',dict(keys=keys,reference='V209 joint',models=NAMES,
           source_sha256={k:digest(ROOT/k) for k in ('v211/masked.py','v211/profiles.py','v211/context.py','v209/checks.py','v200/evaluate.py')},
           intervention='History masks and item-view cutoffs as in V209. Category-level profiles in columns 9, 12 and 13 are retained. The history control uses the archived V207 logits, without refitting or altering its model features. Predictive scores and membership of V209 are recalculated at each cutoff and repeat. Repeats are averaged per query before paired intervals.'))
if __name__=='__main__':evaluate(sys.argv[1:] or ['gap','d3','d4'])
