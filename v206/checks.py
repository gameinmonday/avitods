"""Recompute on censored histories and compare directly to V201 on every shared mask."""
from v206.interior import OUT,ROOT,ALL,NAMES,features,apply,verify_sources,codes,np,pd,write,digest
from v200.evaluate import CUTS,sample,report,CACHE
import json

def factory(b,a,key,ix,small):
    cached={}
    x=codes()[small.d.rows]
    for cut in CUTS:
        t=a[ix,:14].copy()
        t[(t[:,8]>0)&(t[:,10]<cut),8]=0
        cached[cut]=features(small,t,x)
    return lambda v,cut:apply(small,v,cached[cut])

def check_table(tag,t,rep=False):
    key,filename=('rep',f'{tag}_masks.csv') if rep else ('scenario',f'{tag}.csv')
    ref=pd.read_csv(ROOT/f'results_v201/checks/{filename}',float_precision='round_trip',dtype={key:str})
    anchor=ref[ref.model=='follow'].drop(columns=['model']).set_index(key)
    ours=t[t.model=='v201'].copy()
    ours[key]=ours[key].astype(str)
    ours=ours.drop(columns=['model']).set_index(key)
    assert set(ours.index)==set(anchor.index)
    np.testing.assert_allclose(ours.loc[anchor.index,anchor.columns],anchor,rtol=0.,atol=2.e-13)


def main():
    verify_sources()
    old=OUT.parent/'checks'
    dest=OUT.parent/'checks_v201'
    for folder in (old,dest):folder.mkdir(exist_ok=True,parents=True)
    samples={};ids={}
    for key in ['gap','d3','d4']:
        samples[key],ids[key]=sample(key,factory,OUT,ALL)
        for k in NAMES:
            np.testing.assert_array_equal(samples[key][k][:,:,2:],samples[key]['v201'][:,:,2:])
    relative={key:dict(block,v183=block['v201']) for key,block in samples.items()}
    for tag in ['gap','d3','d4','late']:
        keys=['d3','d4'] if tag=='late' else [tag]
        res,rep=report(samples,ids,ALL,keys)
        table=pd.DataFrame(res)
        runs=pd.DataFrame(rep)
        check_table(tag,table)
        check_table(tag,runs,rep=True)
        table.to_csv(old/f'{tag}.csv',index=False)
        runs.to_csv(old/f'{tag}_masks.csv',index=False)
        paired,by_mask=report(relative,ids,NAMES,keys)
        t=pd.DataFrame(paired).rename(columns={'v183':'v201'})
        v=pd.DataFrame(by_mask).rename(columns={'v183':'v201'})
        assert not t[['open_slots','contact_slots']].to_numpy().any()
        assert not v[['open_slots','contact_slots']].to_numpy().any()
        t.to_csv(dest/f'{tag}.csv',index=False)
        v.to_csv(dest/f'{tag}_masks.csv',index=False)
        print(tag,t[t.scenario=='test_mix'].to_string(index=False),v.assign(win=v.delta>0).groupby('model').win.sum().to_dict(),flush=True)
    verify_sources()
    states={}
    for key in samples:
        path=CACHE/f'{key}.npy'
        states[key]=digest(path)
        assert states[key]==json.loads((ROOT/f'results_v200/masks/{key}.json').read_text())['sha']
    write(dest/'audit.json',dict(verified='Matches V201 control for all 61 conditions per path and all twelve masks per period. Contact and open membership are invariant at each query. V196 sources and V200 mask hashes checked before and after the replay.',
            input_sha256=states,source_sha256={f:digest(ROOT/f) for f in ('v206/checks.py','v206/gap.py','v206/interior.py','v206/prior.sha256')},
            checked_files={p.name:digest(p) for p in sorted(dest.glob('*.csv'))}))

if __name__=='__main__':main()
