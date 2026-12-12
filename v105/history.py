"""Look for historical batch evidence when the nearest neighbour is missing in today's slate."""
import json
from v82.protect import ROOT,baseline,write,changes,np,evaluate
from v102.burst import effects,array,OUT as OLD
from v9.history_shift import keys
from v59.rediscovery import SPEC as V59
from v19.bench import details,pd
OUT=ROOT/'results_v105/history'
NAMES=['historical','persist','wide']
SPEC=dict(primary='historical',anchor='V102 different',schedule=V59['schedule'],
    hypothesis='A seller posting many listings can have one listing left in today’s most relevant group. Earlier simultaneous peers may reveal this even if none remain. Use previous dates and pre-show features only.',
    rule='For each exact item take the most recent date with at least one neighbouring listing published within (0,90) seconds. Require consistent item age progression with dates and unchanged price. Apply half the V102 effect when the current nearest gap exceeds 90s. Controls require two separate dates of support or accept ties in prior dates.',
    acceptance='D0 unchanged, early and D3 3/5, D4, late, and all positive vs V102 including shifted late and shifted total. Conditional upon these run shift checks before a release.')
def anchor(b,a,base,v):
    z,_=baseline(b,a,base,v)
    w=z+changes(b.d.group,a)[0]['two_days']
    return z,w,w+effects(a,array(b,'offer_shape','v2/cache'))['different']
def run(file,spec,fn,out,names):
    evaluate(file,spec,fn,out,names)
    df=pd.read_csv(out/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(OLD/'per_query.csv.gz',usecols=['query_index','different'],float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(df.v102,ref.loc[df.query_index,'different'])
    stats={}
    for k in names:
        s=details(df.drop(columns='v15').rename(columns={'v102':'v15',k:'candidate'}))
        stats[k]=json.loads(json.dumps(s).replace('v15','v102'))
        print(k,'vs V102',[round(y['vs_v15']['mean']*1e6) for y in s['days'].values()],s['fold_wins'],*[round(s[p][col]['mean']*1e6) for p in ['all','late','contacts'] for col in ['vs_v15','weighted_vs_v15']])
    write(out/'against_v102.json',stats)
def column(part,k,where='cache'):
    return np.load(ROOT/where/f'{k}_{part}.npy',mmap_mode='r')
def history(part,folder=OUT):
    x=column('train','X');day=column('train','day')
    src=keys('train');ix=keys(part) if part=='test' else src
    sh=column('train','offer_shape','v2/cache')
    sec=np.expm1(np.nan_to_num(sh[:,0].astype(float),nan=12))*60.
    cand=np.flatnonzero(sec<90)
    frame=pd.DataFrame(dict(item=src[cand],day=day[cand],age=x[cand,2],p=x[cand,1],sec=sec[cand]))
    dest=column(part,'X');when=column(part,'day')
    resolved=column(part,'offer_shape','v2/cache')[:,0] >= np.log1p(1.5)
    out=np.zeros((len(dest),3),np.float32)
    counts={}
    for target in (range(1,5) if part=='train' else ['test']):
        hist=frame[frame.day.isin(SPEC['schedule'][str(target)])]
        pos=np.flatnonzero(resolved & ((when==target) if part=='train' else True))
        for broad in [False,True]:
            tmp=hist if broad else hist[hist.sec>0]
            sorted_frame=tmp.sort_values(['day','sec'],ascending=[False,True])
            data=sorted_frame.drop_duplicates('item').set_index('item')
            query=data.index.get_indexer(ix[pos])
            active=pos[query>=0]
            before=data.iloc[query[query>=0]]
            age=dest[active,2]-before.age.to_numpy()
            elapsed=when[active]-before.day.to_numpy()
            stable=(abs(age-elapsed)<=1.0001)&(age>0)&(dest[active,1]==before.p.to_numpy())
            w=-.15*stable*np.interp(before.sec.to_numpy(),[30.,90.],[1.,0.])
            if broad:out[active,2]=w
            else:
                support=tmp.groupby('item').day.nunique().reindex(before.index).to_numpy()
                out[active,0]=w
                out[active,1]=w*(support>=2)
        counts[str(target)]=dict(zip(NAMES,np.count_nonzero(out[pos],axis=0).tolist()))
    folder.mkdir(exist_ok=True,parents=True)
    write(folder/f'coverage_{part}.json',counts)
    np.save(folder/f'{part}.npy',out)
def variants(b,a,base,v):
    z,w,w102=anchor(b,a,base,v)
    d=np.load(OUT/'train.npy',mmap_mode='r')[b.d.rows]
    return dict(v67=z,v81=w,v102=w102,**{k:w102+col*(1-.5*(a[:,8]>0)) for k,col in zip(NAMES,d.T)})
if __name__=='__main__':
    history('train');history('test')
    run('v105/history.py',SPEC,variants,OUT,NAMES)
