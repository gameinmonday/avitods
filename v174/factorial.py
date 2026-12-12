"""Switch the base and the co-view head independently on D4, keeping the observed slates fixed."""
from v138.cache import dataset
from v164.context import current,ROOT,np,pd,PreparedNDCG,write,digest
from v168.train import block
from v168.recover import fit,transfers,pairs,examples,torch
from v171.contrast import contrast
OUT=ROOT/'results_v174/crossed'
GAP=ROOT/'results_v171/gap'
def one(b,a,history):
    model=fit(history,False)
    d=pairs(b,a)
    x,y=transfers(model,a,d)
    effects=contrast(b,a,model,d)
    return dict(raw=x,short=y,centered=effects['specific'],centered_short=effects['recent'])
def run():
    torch.set_num_threads(1)
    history=[examples(pairs(*block(day))) for day in range(3)]
    b,a,z=dataset(4)
    gap=GAP/'.scratch/base_full.npy'
    control=np.load(gap)
    main=current(b,a,z)[0]
    assert control.shape==main.shape and np.isfinite(control).all()
    baselines={'D0':control,'standard':main}
    outcomes={'D0':one(b,a,history[:1]),'D0-2':one(b,a,history)}
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y);ok=m.ideal>0
    assert ok.sum()==6397
    np.testing.assert_allclose(m.mean(control),.3075425016796656,rtol=0,atol=1.e-14)
    models=dict(raw=(168,'recover','affinity'),short=(168,'recover','recent'),centered=(171,'contrast','specific'),centered_short=(171,'contrast','recent'))
    rows=[];changes={};deltas={}
    for base_name,base in baselines.items():
        prior=m.per_query(base)[ok]
        for days,scores in outcomes.items():
            for k,delta in scores.items():
                new=m.per_query(base+delta)[ok]
                step=new-prior
                v,folder,name=models[k]
                if base_name=='standard' and days=='D0-2':
                    orig=pd.read_csv(ROOT/f'results_v{v}/{folder}/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
                    np.testing.assert_array_equal(orig.loc[m.group_ids[ok],name],new)
                if base_name=='D0' and days=='D0':
                    with np.load(ROOT/f'results_v{v}/gap/.scratch/adjustments.npz') as archive:
                        np.testing.assert_array_equal(archive[f'{name}_0'],delta)
                rows.append(dict(base=base_name,head=days,method=k,n=len(new),baseline=prior.mean(),ndcg=new.mean(),delta=step.mean(),
                        wins=int((step>1e-14).sum()),losses=int((step< -1e-14).sum())))
                changes[base_name,days,k]=step
                deltas[base_name,days,k]=step.mean()
    impact=[]
    for k in models:
        d00,d01,d10,d11=[deltas[a,b,k] for a,b in [('D0','D0'),('D0','D0-2'),('standard','D0'),('standard','D0-2')]]
        base=((d10-d00)+(d11-d01))*.5
        head=((d01-d00)+(d11-d10))*.5
        np.testing.assert_allclose(base+head,d11-d00,rtol=0,atol=1.e-15)
        first=changes['D0','D0',k];second=changes['standard','D0-2',k]
        impact.append(dict(method=k,gap=d00,ordinary=d11,difference=d11-d00,base_switch=base,head_switch=head,
            interaction=d11-d10-d01+d00,shared_moves=int(((first!=0)&(second!=0)).sum()),
            same_direction=int((first*second>0).sum()),opposite_direction=int((first*second<0).sum())))
    OUT.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(OUT/'crossed.csv',index=False)
    pd.DataFrame(impact).to_csv(OUT/'attribution.csv',index=False)
    write(OUT/'design.json',dict(sha256=digest(ROOT/'v174/factorial.py'),gap_score_sha256=digest(gap),
        definition='Same complete D4 slates, V161 ordinary vs D0-only score, V168 retrieval training days varied independently. Compare deltas relative to corresponding base. Average marginal changes over the two switch orders. Descriptive counterfactual, not independent dates.'))
    print(pd.DataFrame(rows).round(7).to_string(index=False));print(pd.DataFrame(impact).round(7).to_string(index=False))
if __name__=='__main__':run()
