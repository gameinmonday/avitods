"""Evaluate three salience rules jointly with identical V118 masks, base and top-ten discount."""
import resource
from v126.stress import (Triad,Reference,direct,CUTS,COMPS,REPS,ROOT,V118,model_dir,
    stress79,u,tiny,SlateNet,torch,write,pd,json,np,patch,digest)
from v131.visibility import changes,NAMES,OUT as trial
OUT=ROOT/'results_v131/stress'
BRANCHES=[*NAMES,'intermittent']
assert BRANCHES==['prior','both','stable','intermittent']

class Attribution(Reference):
    def __radd__(self,v67):
        f=self.feed
        w=v67+(f.old[f.index]+f.delta)
        # V126's direct calculation returns two normalized top-ten contributions per call.
        pairs=[direct(f.b,f.metric,w,f.adjustments[left],f.adjustments[right])
               for left,right in zip(BRANCHES[::2],BRANCHES[1::2])]
        f.attribution.append(np.concatenate(pairs,axis=1))
        return w

class Salience(Triad):
    def setup(self,b,a):
        super().setup(b,a)
        return self,Attribution(self),[]
    def __getitem__(self,j):
        self.index=j
        x=self.a.copy()
        hours=CUTS[j]
        x[(x[:,8]>0)&(x[:,10]<hours),8]=0
        ds=changes(self.b,x,pointers=self.pointers,item=self.items)
        active=ds['intermittent']<0
        assert not (active&(x[:,8]>0)).any()
        for name,delta in ds.items():
            assert np.all((delta<=0)&(delta>=-.320000000000001))
            if name=='stable':assert not np.any((delta<0)&~active)
            else:np.testing.assert_array_equal(active,delta<0)
        self.reps[-1]['active'][str(hours)]=dict(rows=int(active.sum()),
                    queries=int(np.logical_or.reduceat(active,self.b.starts).sum()))
        self.adjustments=ds
        # Directly rank V118 in V79's primary slot and V109 in its reference slot.
        return self.old[j]+self.delta+ds['intermittent']

def replay(day,source,feed,shares,previous,locked,old):
    with patch.object(stress79,'price_changes',side_effect=feed.setup),patch.object(u,'prior_rows',side_effect=feed.update):
        frames,*_=stress79.matched(day,source,shares,previous)
    assert feed.reps==locked['coverage'][str(day)]
    assert len(feed.attribution)==1+REPS*len(CUTS)
    ids=feed.metric.group_ids[feed.metric.ideal>0]
    np.testing.assert_array_equal(ids,frames['test_mix'].query_index)
    frames['full']=source.set_index('query_index').loc[ids].reset_index()
    values=np.stack(feed.attribution[1:]).reshape(REPS,len(CUTS),len(ids),len(BRANCHES),len(COMPS))
    means=values.mean(0)
    daily={str(h):means[j] for j,h in enumerate(CUTS)}
    daily.update(full=feed.attribution[0],test_mix=np.einsum('iqka,i->qka',means,shares))
    reps=[]
    for r,s in enumerate(np.einsum('riqka,i->rqka',values,shares)):
        impacts=s[:,:,:2].sum(2).mean(0)
        for i,k in enumerate(BRANCHES):
            reps.append(dict(day=day,rep=r,model=k,n=len(ids),vs_v109=impacts[i],vs_v118=impacts[i]-impacts[-1]))
    for k,x in frames.items():
        stats=daily[k];x['v109']=x.retained_reference
        for i,name in enumerate(BRANCHES):
            predicted=x.v109.to_numpy()+stats[:,i,:2].sum(1)
            if k=='full':
                np.testing.assert_allclose(x[name],predicted,atol=2.e-15,rtol=0)
            else:
                x[name]=predicted
            for j,part in enumerate(COMPS):x[name+'_'+part]=stats[:,i,j]
        np.testing.assert_allclose(x.intermittent,x.recent_budget,atol=2.e-15,rtol=0)
        x['v118']=x.recent_budget
        ref=old[(old.scenario==k)&(old.period==f'day{day}')&(old.model=='intermittent')&(old.ref=='v109')].iloc[0]
        np.testing.assert_allclose([x.v118.mean(),x.v109.mean()],[ref.ndcg,ref.reference],atol=2.e-15,rtol=0)
    print('verified',day,len(ids),'all original rows, V109 and V118 on all horizons',flush=True)
    return frames,reps

def totals(x,scenario,period):
    rows=stress79.compare(x,scenario,period,NAMES,['v109','v118','blend99'])
    acts=[]
    for name in BRANCHES:
        for ref in (['v109'] if name=='intermittent' else ['v109','v118']):
            parts={}
            for part in COMPS:
                value=x[name+'_'+part]
                if ref=='v118':value=value-x['intermittent_'+part]
                parts[part]=value.mean() if part.endswith('_gain') else value.sum()
            np.testing.assert_allclose(parts['open_gain']+parts['contact_gain'],(x[name]-x[ref]).mean(),atol=1.e-15,rtol=0)
            acts.append(dict(scenario=scenario,period=period,n=len(x),model=name,reference=ref,**parts))
    return rows,acts

def main():
    torch.set_num_threads(1)
    raw=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    model=SlateNet(len(raw.names)+18)
    model.load_state_dict(torch.load(model_dir/'late.pt',map_location='cpu',weights_only=True))
    controls=stress79.original()
    data=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip')
    source=controls.merge(data[['query_index','day','v109',*BRANCHES]],on=['day','query_index'],validate='1:1')
    assert len(source)==31292
    source['recent_budget']=source.intermittent
    source['retained_reference']=source.v109
    prev=pd.read_csv(stress79.previous_stress.OUT/'summary.csv',float_precision='round_trip')
    old=pd.read_csv(V118/'summary.csv',float_precision='round_trip')
    locked=json.loads((V118/'recipe.json').read_text())
    shares=np.array(locked['shares'])
    assert REPS==locked['masks'] and list(CUTS)==locked['cutoffs']
    samples={};replicates=[]
    for day in [3,4]:
        feed=Salience(raw,model,u.prior_rows)
        frames,reps=replay(day,source,feed,shares,prev,locked,old)
        for k,x in frames.items():samples.setdefault(k,[]).append(x)
        replicates.extend(reps)
        del feed
    rows=[];effects=[]
    for k,frames in samples.items():
        f=pd.concat(frames,ignore_index=True)
        for period,x in [('day3',frames[0]),('day4',frames[1]),('late',f),('contacts',f[f.n_contacts>0])]:
            r,e=totals(x,k,period);rows.extend(r);effects.extend(e)
    out=pd.DataFrame(rows);parts=pd.DataFrame(effects)
    OUT.mkdir(parents=True,exist_ok=True)
    out.to_csv(OUT/'summary.csv',index=False)
    parts.to_csv(OUT/'actions.csv',index=False)
    pd.DataFrame(replicates).to_csv(OUT/'replicates.csv',index=False)
    write(OUT/'recipe.json',dict(masks=REPS,shares=shares.tolist(),cutoffs=CUTS,variants=BRANCHES,
        source_sha256={s:digest(ROOT/s) for s in ['v131/visibility.py','v131/stress.py','v126/stress.py','v118/trajectory.py','v118/skip.py','v118/stress.py','v109/stress.py']},
        checks='Recompute V109 and all V131 variants jointly. Evaluate direct opening and contact contributions with fixed full IDCG. Check V118 counts against the 12 masks and 5 horizons. Verify V109/V118 average NDCG under all horizons and every eligible original row for all variants. Gains are means per eligible slate, slot changes are net counts averaged over masks.',
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print(out[(out.scenario.isin(['test_mix','full']))&(out.period=='late')&(out.ref!='blend99')].to_string(index=False))
    print(parts[(parts.scenario.isin(['test_mix','full']))&(parts.period=='late')].to_string(index=False))
if __name__=='__main__':main()
