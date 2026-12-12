"""Measure initialization sensitivity of the V171 retrieval contrast on frozen V161."""
from unittest.mock import patch
from v168 import recover as r
from v169.seeds import SEEDS
from v171 import contrast as c
from v164.context import (current,trial,ROOT,write,digest,against,PreparedNDCG,np,pd)
from v138.cache import OUT as CACHE

OUT=ROOT/'results_v172/seeds'
NAMES=['average','short','fade']
SETTINGS=['specific','recent']
SPEC=dict(primary='average',anchor='V161 repeated',seeds=SEEDS,
    source={name:digest(ROOT/name) for name in ['v164/context.py','v168/recover.py','v169/seeds.py','v171/contrast.py']},
    schedule={'0':[],'1':[0],'2':[0,1],'3':[0,1,2],'4':[0,1,2]},
    hypothesis='Subtracting the centered retrieval response of other possible anchors from that of actually viewed anchors should help over many initializations.',
    rule='Use the same seven V169 initializations. For each seed evaluate V171 specific and recent after their original clipping and view weighting. Before sorting, average the seven corrections separately. Also evaluate the half-sum of those averages. Keep V161 on D0 and reuse the frozen D3 models on D4.',
    checks='Unseen items only. Check seed 16801 against V171 for every eligible query, including its diagnostic positive setting. No ranking or selection among seeds.',
    gate='Positive early, D3 with 3/5 parts, D4, all, late and weighted all/late vs V161. Review direct contacts plus gap and stress before adoption. Reused dates.')


def models(history):
    result=[]
    for seed in SEEDS:
        with patch.dict(r.SPEC,seed=seed):
            result.append(r.fit(history,False))
    return result


def ensemble(b,a,d,nets):
    # Alternate anchor locations and features depend on the slate only, never on the network.
    fake=c.controls(b,a)
    with patch.object(c,'controls',return_value=fake) as cached:
        for seed,net in zip(SEEDS,nets,strict=True):
            values=c.contrast(b,a,net,d)
            for v in values.values():
                assert np.isfinite(v).all() and not np.any(v[a[:,8]>0])
            yield seed,values
        assert cached.call_count==len(SEEDS)


def combine(full,short):
    left=np.mean(full,axis=0)
    right=np.mean(short,axis=0)
    return dict(average=left,short=right,fade=.5*(left+right))


class Sweep:
    def __init__(self):
        self.history=[]
        self.rows=[]
        self.nets=None
        self.ref=pd.read_csv(c.OUT/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
        assert SEEDS[0]==r.SPEC['seed'] and len(SEEDS)==len(set(SEEDS))==7

    def __call__(self,b,a,z):
        day=int(b.d.name)
        assert list(range(len(self.history)))==SPEC['schedule'][str(day)]
        base=current(b,a,z)[0]
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        select=m.ideal>0
        prior=m.per_query(base)[select]
        ref=self.ref.loc[m.group_ids[select]]
        assert (ref.day==day).all()
        w=ref.pooled_odds.clip(.2,5.).to_numpy()
        d=r.pairs(b,a)
        branches={k:[] for k in SETTINGS}
        if day==0:
            zero=np.zeros_like(base)
            jobs=((seed,{k:zero for k in c.NAMES}) for seed in SEEDS)
        else:
            if day<4:self.nets=models(self.history)
            jobs=ensemble(b,a,d,self.nets)
        for seed,values in jobs:
            for name,v in values.items():
                if seed!=SEEDS[0] and name not in SETTINGS:continue
                score=m.per_query(base+v)[select]
                if seed==SEEDS[0]:
                    np.testing.assert_array_equal(score,ref[name].to_numpy())
                if name not in SETTINGS:continue
                branches[name].append(v)
                diff=score-prior
                self.rows.append(dict(day=day,setting=name,seed=seed,n=len(score),
                    ndcg=score.mean(),delta=diff.mean(),weighted_delta=np.average(diff,weights=w),weight_sum=w.sum(),
                    wins=int((diff>1e-14).sum()),losses=int((diff< -1e-14).sum())))
        if day<3:self.history.append(r.examples(d))
        assert all(len(x)==len(SEEDS) for x in branches.values())
        updates=combine(*(branches[k] for k in SETTINGS))
        print('day',day,'verified 16801 on',len(prior),'slates, all seven seeds ready',flush=True)
        return {k:base+v for k,v in updates.items()}


def report(records):
    f=pd.DataFrame(records)
    assert len(f)==70
    f.to_csv(OUT/'seed_by_day.csv',index=False)
    summary=[]
    for (setting,seed),g in f.groupby(['setting','seed']):
        row=dict(setting=setting,seed=seed,positive_days=int((g.delta>1e-14).sum()))
        for name,q in [('delta',g),('early',g[g.day<3]),('late',g[g.day>=3])]:
            row[name]=np.average(q.delta,weights=q.n)
            row['weighted_'+name]=np.average(q.weighted_delta,weights=q.weight_sum)
        summary.append(row)
    t=pd.DataFrame(summary)
    t.to_csv(OUT/'stability.csv',index=False)
    print(t.to_string(index=False,float_format='%.9f'.__mod__))
    metrics=pd.read_csv(OUT/'vs_v161.csv',float_precision='round_trip')
    actions=pd.read_csv(OUT/'actions_vs_v161.csv',float_precision='round_trip')
    direct=[]
    for period,g in [*actions.groupby('day'),('early',actions[actions.day<3]),('late',actions[actions.day>=3]),('all',actions)]:
        a=g.drop(columns='day').groupby('name').sum()
        a['opens']=a.weighted_opens/a.n
        a['contacts']=a.weighted_contacts/a.n
        a['period']=str(period)
        ref=metrics[metrics.period==str(period)].set_index('model').loc[a.index]
        np.testing.assert_allclose(a.opens+a.contacts,ref.delta,atol=2e-15,rtol=0)
        direct.append(a.reset_index())
    tab=pd.concat(direct)
    tab.to_csv(OUT/'direct.csv',index=False)
    checks={}
    for k in NAMES:
        q=metrics[metrics.model==k].set_index('period')
        tests={p:bool(q.loc[p,'delta']>1e-14) for p in ['early','3','4','late','all']}
        tests.update({p+'_weighted':bool(q.loc[p,'weighted_delta']>1e-14) for p in ['all','late']})
        wins=int((q.loc[q.index.str.startswith('d3_'),'delta']>1e-14).sum())
        tests['folds']=wins>=3
        contact=float(tab[(tab.name==k)&(tab.period=='all')].contacts.iloc[0])
        checks[k]=dict(criteria=tests,fold_wins=wins,ordinary_gate=all(tests.values()),direct_contacts=contact)
    write(OUT/'gate.json',checks)


if __name__=='__main__':
    if not (CACHE/'manifest.json').exists():
        raise RuntimeError('Build the frozen V138 scores first')
    r.torch.set_num_threads(1)
    r.torch.set_num_interop_threads(1)
    sweep=Sweep()
    trial('v172/seeds.py',SPEC,OUT,sweep,NAMES)
    against(OUT,NAMES)
    report(sweep.rows)
