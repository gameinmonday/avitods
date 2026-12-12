"""Independent A-to-C support reconstruction, matched five-date comparisons and direct effects."""
from collections import defaultdict
from types import SimpleNamespace
import json,resource
from scipy.stats import t
from v126.fan import features,OUT as trial,ROOT,np,pd,previous,keys,write
from v118.skip import adjustment
from v118.trajectory import OUT as trial118
from v27.uncertainty import ci
from evaluate import group_starts
OUT=ROOT/'results_v126/audit'

def independent(b,a,item,prior):
    """Construct per-search adjacency maps from V20's past-item pointers without calling links()."""
    prev,ok,dt=prior
    row=np.repeat(np.arange(len(b.starts)),b.sizes)
    valid=np.flatnonzero(ok&(dt>=2.)&(dt<=1800.)&(a[:,4]==a[prev,4])&(a[:,8]==a[prev,8])&(a[:,9]==a[prev,9]))
    assert np.all(item[prev[valid]]==item[valid])
    assert np.all(a[prev[valid],2]<a[valid,2])
    assert np.all(a[prev[valid],7]==a[valid,7])
    arcs=defaultdict(list)
    for i in valid:arcs[(row[i],row[prev[i]])].append(i)
    best={};lag={};strong={}
    for (now,past),indices in arcs.items():
        if len(indices)<2:continue
        lo=min(dt[i] for i in indices);hi=max(dt[i] for i in indices)
        if hi-lo>20:continue
        key=(hi,-len(indices),past)
        if now not in best or key<best[now]:
            best[now]=key
            lag[now]=(hi+lo)/2
        strong[now,past]=(lo,indices)
    penalty=np.zeros(len(a))
    temporal=[];counts=[]
    for now,(_,neg,mid) in best.items():
        if mid not in best:continue
        past=best[mid][-1]
        if (now,past) not in strong:continue
        lo,indices=strong[now,past]
        if lo<lag[now]+20:continue
        assert len({now,mid,past})==3
        shared=item[b.starts[mid]:b.starts[mid]+b.sizes[mid]]
        for i in indices:
            if a[i,8]!=0 or item[i] in shared:continue
            x=-.32*np.interp(-neg/b.sizes[now],[.2,.5],[1.,0.])*np.interp(a[i,16],[.5,.85],[.30,1.])
            penalty[i]=x
            if x:
                temporal.append(abs(dt[i]-lag[now]-lag[mid]))
                counts.append(len(indices))
    return penalty,dict(max_clock_error_seconds=max(temporal,default=0.),outside_30s=int(sum(v>30 for v in temporal)),
                       min_direct_support=min(counts,default=0),mean_direct_support=float(np.mean(counts)) if counts else 0.)

def audit(part):
    g=np.load(ROOT/f'cache/g_{part}.npy',mmap_mode='r')
    a=np.load(ROOT/f'cache/X_{part}.npy',mmap_mode='r')
    day=np.load(ROOT/f'cache/day_{part}.npy',mmap_mode='r')
    key=keys(part)
    rows=[]
    for d in np.unique(day):
        ix=np.flatnonzero(day==d)
        starts=group_starts(g[ix])
        b=SimpleNamespace(d=SimpleNamespace(name=part,rows=ix,group=g[ix]),starts=starts,sizes=np.diff(np.r_[starts,len(ix)]))
        item=key[ix]
        x=a[ix];prior=previous(b,x)
        estimates=features(b,x,prior=prior,item=item)
        ref=adjustment(b,x,prior=prior,item=item)
        candidate=estimates['triad']
        independent_scores,proof=independent(b,x,item,prior)
        np.testing.assert_array_equal(independent_scores,candidate)
        np.testing.assert_array_equal(estimates['outside']+candidate,estimates['double'])
        def coverage(changed):
            return dict(rows=int(changed.sum()),queries=int(np.logical_or.reduceat(changed,starts).sum()))
        obs={k:coverage(s<0) for k,s in estimates.items()}
        if part=='train':assert obs==json.loads((trial/f'coverage_{d}.json').read_text())
        else:write(OUT/f'coverage_test{d}.json',obs)
        s=str(d) if part=='train' else f'test{d}'
        assert coverage(ref!=0)==json.loads((trial118/f'coverage_{s}.json').read_text())['intermittent']
        report=dict(part=part,day=int(d),rows=len(ix),queries=len(starts),**proof)
        for keyname,mask in [('v109_to_v118',ref!=0),('v109_to_triad',candidate!=0),('v118_to_triad',ref!=candidate),('added_vs_v118',(ref==0)&(candidate!=0))]:
            report.update({keyname+'_'+k:v for k,v in coverage(mask).items()})
        rows.append(report)
        print('Verified',part,d,report['v109_to_triad_queries'],'displays, max clock error',proof['max_clock_error_seconds'],flush=True)
    return rows

def compare():
    src=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip')
    archived=pd.read_csv(trial118/'per_query.csv.gz',float_precision='round_trip',usecols=['query_index','day','intermittent','v109'])
    clusters=pd.read_csv(ROOT/'results_v21/audit/clusters.csv.gz',usecols=['day','query_index','component'])
    x=src.merge(archived,on=['query_index','day','v109'],validate='1:1').merge(clusters,on=['day','query_index'],validate='1:1')
    x['v118']=x.intermittent
    assert len(x)==31292
    r=[]
    for label,frame in [('all',x),('early',x[x.day<3]),('late',x[x.day>=3]),('contacts',x[x.n_contacts>0])]+[(f'day{d}',x[x.day==d]) for d in range(5)]:
        labels=pd.MultiIndex.from_frame(frame[['day','component']])
        for other in ['v109','v118','blend99']:
            delta=(frame.triad-frame[other]).to_numpy()
            estimate=ci(delta,np.ones(len(frame)),labels)
            weighted=ci(delta,frame.pooled_odds.to_numpy().clip(.2,5.),labels)
            df=estimate['clusters']-1
            err=(estimate['ci95'][1]-estimate['mean'])/t.ppf(.975,df)*t.ppf(1-.025/3,df)
            r.append(dict(period=label,model='triad',reference=other,observations=len(frame),ndcg=frame.triad.mean(),
                     reference_ndcg=frame[other].mean(),delta=estimate['mean'],low95=estimate['ci95'][0],high95=estimate['ci95'][1],
                     low_after_three=estimate['mean']-err,high_after_three=estimate['mean']+err,
                     weighted=weighted['mean'],wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    tab=pd.DataFrame(r)
    tab.to_csv(OUT/'paired.csv',index=False)
    print(tab[tab.period.isin(['all','late'])].to_string(index=False))
    hist=pd.read_csv(trial118/'actions.csv')
    new=pd.read_csv(trial/'actions.csv')
    pd.testing.assert_frame_equal(new[new.name=='v109'].reset_index(drop=True),hist[hist.name=='v109'].reset_index(drop=True))
    actions=pd.concat([new,hist[hist.name=='intermittent'].assign(name='v118')],ignore_index=True)
    daily=[]
    for period,frame in [('all',actions),('late',actions[actions.day>=3])]+[(f'day{d}',actions[actions.day==d]) for d in range(5)]:
        agg=frame.groupby('name').sum()
        for other in ['v109','v118']:
            change=agg.loc['triad']-agg.loc[other]
            n=agg.loc['triad','n']
            entry=dict(period=period,reference=other,n=int(n),open_gain=change.weighted_opens/n,contact_gain=change.weighted_contacts/n,
                        open_slots=int(change.open_slots),contact_slots=int(change.contact_slots))
            expected=tab[(tab.period==period)&(tab.reference==other)].iloc[0].delta
            np.testing.assert_allclose(entry['open_gain']+entry['contact_gain'],expected,atol=1.e-15,rtol=0)
            daily.append(entry)
    daily=pd.DataFrame(daily)
    daily.to_csv(OUT/'actions.csv',index=False)
    print(daily.head(4).to_string(index=False))
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    compare()
    rows=audit('test')+audit('train')
    pd.DataFrame(rows).to_csv(OUT/'coverage.csv',index=False)
    write(OUT/'verification.json',dict(all_rows=sum(row['rows'] for row in rows),exact=True,
       scope='Rebuild supported edges and the complete triad adjustment with a second implementation on all ten dates. V20 previous-item pointers use the same cache.',
       peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
