"""Measure age-related decay in rediscovered item evidence, independently of V45 catalogue."""
import json
from v57.boundary import experiment,ROOT,np,pd,write
from v19.bench import details
from v59.rediscovery import signal,SPEC as base_spec
from v9.history_shift import keys
OUT=ROOT/'results_v61/age'
SPEC={'primary':'decay','motivation':'V59 sensitivity on days 3 and 4 to omitting day 2 from history. Test a gradual decay when the most recent observation is getting older. Controls ignore the recent archive gap and use only the last date, respectively. The test period starts after three missing dates.',
    'schedule':base_spec['schedule'],'rule':'Three-day half-life. Main caps days after the last observation at a calendar lag of two at full strength. Archive-only time versus true time. All V59 features and weights unchanged.',
    'gate':'D3 and D4, weighted and raw pooled and late >0 vs V59. D3 >=3 winning folds. D0 & D1 unchanged. Descriptive tests for history dependence, no use of past clicks.'}
def ages(part):
    key=keys('train')
    day=np.load(ROOT/'cache/day_train.npy',mmap_mode='r')
    target=key if part=='train' else keys('test')
    t=day if part=='train' else np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    arr=np.zeros((len(target),2),dtype=np.int16)
    last=None
    for d in (range(1,5) if part=='train' else ['test']):
        dates=SPEC['schedule'][str(d)]
        if last!=dates:
            chosen=np.concatenate([np.flatnonzero(day==j) for j in dates[::-1]])
            k,first=np.unique(key[chosen],return_index=True)
            when=day[chosen[first]];last=dates
        j=np.flatnonzero(t==d) if part=='train' else np.arange(len(t))
        p=np.searchsorted(k,target[j]).clip(max=len(k)-1)
        ok=k[p]==target[j];pos=j[ok];prev=when[p[ok]]
        arr[pos,0]=t[pos]-prev
        arr[pos,1]=max(dates)-prev
        assert (arr[pos,0]>0).all()
    OUT.mkdir(exist_ok=True,parents=True)
    np.save(OUT/f'{part}.npy',arr)
    write(OUT/f'coverage_{part}.json',{'calendar_lag':np.bincount(arr[:,0]).tolist(),'archive_lag_including_unseen_zero':np.bincount(arr[:,1]).tolist()})
def variants(b,a,base,v):
    part='test' if b.d.name=='test' else 'train'
    if not (OUT/f'{part}.npy').exists():ages(part)
    lag,history=np.load(OUT/f'{part}.npy',mmap_mode='r')[b.d.rows].T.astype(float)
    bonus=signal(b,a)['affordable']
    assert np.all((lag>0)|(bonus==0))
    return dict(decay=v+bonus*2**(-np.maximum(0,lag-2)/3),relative=v+bonus*2**(-history/3),latest=v+bonus*(history==0))
def against59(out,names):
    df=pd.read_csv(out/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(ROOT/'results_v59/rediscovery/per_query.csv.gz',usecols=['query_index','affordable'],float_precision='round_trip').rename(columns={'affordable':'v59'})
    x=df.merge(ref,on='query_index',how='left',validate='1:1')
    assert len(x)==31292 and x.v59.notna().all()
    stats={}
    for name in names:
        s=details(x.drop(columns='v15').rename(columns={'v59':'v15',name:'candidate'}))
        stats[name]=json.loads(json.dumps(s).replace('v15','v59'))
        print(name,'vs 59',[round(y['vs_v15']['mean']*1e6) for y in s['days'].values()],s['fold_wins'],*[round(s[k][p]['mean']*1e6) for k in ['all','late'] for p in ['vs_v15','weighted_vs_v15']])
    write(out/'against_v59.json',stats)
if __name__=='__main__':
    experiment('v61/age.py',SPEC,variants,OUT)
    against59(OUT,['decay','relative','latest'])
    ages('test')
