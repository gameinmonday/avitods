"""Paired V126/V118/V109 stress with direct action attribution on every affected slate."""
import resource
from v118.stress import (ChainFeed,ROOT,stress79,u,tiny,SlateNet,torch,write,pd,json,np,
    patch,V109,model_dir,adjustment,digest,trial as study118,OUT as V118)
from v126.fan import features,OUT as trial
OUT=ROOT/'results_v126/stress'
CUTS=stress79.s40.CUTS
REPS=u.SPEC['seeds']
COMPS=['open_gain','contact_gain','open_slots','contact_slots']

def direct(b,metric,w,fan,skip):
    """Attribute the change in NDCG at fixed query IDCG, in original eligible query order."""
    mask=(metric.ideal>0)&np.logical_or.reduceat((skip!=0)|(fan!=0),b.starts)
    report=np.zeros((len(b.starts),2,len(COMPS)))
    ix=np.flatnonzero(np.repeat(mask,b.sizes))
    if len(ix):
        n=b.sizes[mask]
        take=np.minimum(n,10)
        off=np.cumsum(take)-take
        rank=np.arange(take.sum())-np.repeat(off,take)
        loc=np.repeat(np.cumsum(n)-n,take)+rank
        weight=metric.discount[rank]/np.repeat(metric.ideal[mask],take)
        def measure(score):
            order=np.lexsort((b.d.item[ix],-score,b.d.group[ix]))
            label=b.d.y[ix[order[loc]]]
            values=np.column_stack(((label==1)*weight,(label==3)*3*weight,label==1,label==3))
            return np.add.reduceat(values,off,axis=0)
        ref=measure(w[ix])
        for i,d in enumerate([fan,skip]):
            report[mask,i]=measure(w[ix]+d[ix])-ref
    return report[metric.ideal>0]

class Reference:
    """Route the reference addition through an observer before V79 calls per_query."""
    __array_priority__=1000
    def __init__(self,feed):self.feed=feed
    def __getitem__(self,k):
        assert k==self.feed.index
        return self
    def __radd__(self,v67):
        f=self.feed
        w=v67+(f.old[f.index]+f.delta)
        f.attribution.append(direct(f.b,f.metric,w,f.triad,f.skip))
        return w

class Triad(ChainFeed):
    def setup(self,b,a):
        super().setup(b,a)
        self.attribution=[]
        self.metric=u.PreparedNDCG(b.d.group,b.d.item,b.d.y)
        return self,Reference(self),[]
    def __getitem__(self,j):
        self.index=j
        x=self.a.copy()
        horizon=CUTS[j]
        x[(x[:,8]>0)&(x[:,10]<horizon),8]=0
        d=features(self.b,x,prior=self.pointers,item=self.items)
        np.testing.assert_array_equal(d['triad']+d['outside'],d['double'])
        self.triad=d['triad']
        self.skip=adjustment(self.b,x,prior=self.pointers,item=self.items)
        if len(self.reps)==1:
            np.testing.assert_array_equal(features(self.b,x)['triad'],self.triad)
        counts={}
        for name,value in [('triad',self.triad),('v118',self.skip)]:
            counts[name]=dict(rows=int(np.count_nonzero(value)),
                queries=int(np.logical_or.reduceat(value!=0,self.b.starts).sum()))
        self.reps[-1]['active'][str(horizon)]=counts
        return self.old[j]+self.delta+self.triad

def attach(frame,stats):
    x=frame.copy()
    x['triad']=x.recent_budget
    x['v109']=x.retained_reference
    x['v118']=x.v109+stats[:,1,0]+stats[:,1,1]
    np.testing.assert_allclose(x.triad-x.v109,stats[:,0,:2].sum(1),rtol=0,atol=2e-15)
    for i,name in enumerate(COMPS):
        x[name+'_v109']=stats[:,0,i]
        x[name+'_v118']=stats[:,0,i]-stats[:,1,i]
    return x

def main():
    torch.set_num_threads(1)
    raw=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    model=SlateNet(len(raw.names)+18)
    model.load_state_dict(torch.load(model_dir/'late.pt',map_location='cpu',weights_only=True))
    source=stress79.original()
    for folder,cols in [(trial,['triad','v109']),(study118,['intermittent'])]:
        data=pd.read_csv(folder/'per_query.csv.gz',float_precision='round_trip')
        source=source.merge(data[['query_index','day',*cols]],on=['day','query_index'],validate='1:1')
    assert len(source)==31292
    source['recent_budget']=source.triad
    source['retained_reference']=source.v109
    shares=np.array(json.loads((stress79.previous_stress.OUT/'report.json').read_text())['fractions'])
    prev=pd.read_csv(stress79.previous_stress.OUT/'summary.csv',float_precision='round_trip')
    old=pd.read_csv(V118/'summary.csv',float_precision='round_trip')
    locked=json.loads((V118/'recipe.json').read_text())
    samples={};audit={};replicates=[]
    for day in [3,4]:
        feed=Triad(raw,model,u.prior_rows)
        with patch.object(stress79,'price_changes',side_effect=feed.setup),patch.object(u,'prior_rows',side_effect=feed.update):
            frames,*_=stress79.matched(day,source,shares,prev)
        assert len(feed.reps)==REPS+1 and len(feed.attribution)==1+REPS*len(CUTS)
        for row,ref in zip(feed.reps,locked['coverage'][str(day)]):
            assert {k:row[k] for k in ref if k!='active'}=={k:ref[k] for k in ref if k!='active'}
            assert {k:obs['v118'] for k,obs in row['active'].items()}==ref['active']
        audit[str(day)]=feed.reps
        ids=feed.metric.group_ids[feed.metric.ideal>0]
        full=source.set_index('query_index').loc[ids].reset_index()
        np.testing.assert_array_equal(ids,frames['test_mix'].query_index)
        frames['full']=full
        val=np.stack(feed.attribution[1:]).reshape(REPS,len(CUTS),len(ids),2,len(COMPS))
        means=val.mean(axis=0)
        daily={str(c):means[j] for j,c in enumerate(CUTS)}
        daily.update(full=feed.attribution[0],test_mix=np.einsum('iqka,i->qka',means,shares))
        for r,s in enumerate(np.einsum('riqka,i->rqka',val,shares)):
            a,b=s[:,:,:2].sum(2).mean(0)
            replicates.append(dict(day=day,rep=r,n=len(ids),vs_v109=a,vs_v118=a-b))
        for k,x in frames.items():
            frame=attach(x,daily[k])
            if k=='full':
                np.testing.assert_allclose(frame.v118,x.intermittent,rtol=0,atol=2e-15)
            old_row=old[(old.scenario==k)&(old.period==f'day{day}')&(old.model=='intermittent')&(old.ref=='v109')].iloc[0]
            np.testing.assert_allclose([frame.v118.mean(),frame.v109.mean()],[old_row.ndcg,old_row.reference],rtol=0,atol=2e-15)
            samples.setdefault(k,[]).append(frame)
        print('verified',day,len(frames),'V118 and V109 means',flush=True)
        del feed,val
    rows=[];effects=[]
    for k,frames in samples.items():
        f=pd.concat(frames,ignore_index=True)
        for period,x in [('day3',frames[0]),('day4',frames[1]),('late',f),('contacts',f[f.n_contacts>0])]:
            rows.extend(stress79.compare(x,k,period,['triad'],['v109','v118','v67','blend99']))
            for other in ['v109','v118']:
                parts={n:float(x[n+'_'+other].sum()/(len(x) if n.endswith('gain') else 1)) for n in COMPS}
                np.testing.assert_allclose(parts['open_gain']+parts['contact_gain'],(x.triad-x[other]).mean(),atol=1.e-15,rtol=0)
                effects.append(dict(scenario=k,period=period,reference=other,n=len(x),**parts))
    out=pd.DataFrame(rows)
    OUT.mkdir(parents=True,exist_ok=True)
    out.to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(effects).to_csv(OUT/'actions.csv',index=False)
    pd.DataFrame(replicates).to_csv(OUT/'replicates.csv',index=False)
    write(OUT/'recipe.json',dict(masks=REPS,shares=shares.tolist(),cutoffs=CUTS,coverage=audit,
        source_sha256={s:digest(ROOT/s) for s in ['v126/fan.py','v126/stress.py','v118/trajectory.py','v118/skip.py','v118/stress.py','v109/stress.py']},
        checks='Recompute V109, V118 and V126 under each matched mask and horizon. Verify all V118 and V109 daily means, V118 counts at all cutoffs and V109 swap and retention counts. Check item and contact direct decomposition query by query. Slot deltas are net numbers, averaged over masks. Gain deltas use full IDCG and equal query weights.',
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print(out[(out.scenario.isin(['test_mix','full']))&out.ref.isin(['v109','v118'])].to_string(index=False))
if __name__=='__main__':main()
