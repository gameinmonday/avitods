"""Re-evaluate the fixed V109 veto using the V113 aligned dropout stream."""
from v105.history import anchor,ROOT,np,pd,run
from v113.train import OUT,SPEC
from v109.verify import utility,forecasts,heads,swap,INDIVIDUAL
from v111.contacts import against
from v9.fusion import tiny_scores
from v27.uncertainty import ci
from v79.stress import original

def variants(b,a,base,v):
    z,w,w102=anchor(b,a,base,v)
    ref=swap(b,b.v12,[heads(b).mean(0)],1)
    def veto(gain):
        cancel=np.add.reduceat(gain*np.sign(ref-b.v12),b.starts)<=0
        return w102+np.repeat(cancel,b.sizes)*(b.v12-ref)
    solo=utility(b)
    aligned=forecasts(b,OUT).astype(float).prod(1)
    return dict(v67=z,v81=w,v102=w102,v109=veto(solo['tiny109']),veto=veto(aligned),
                tiny113=aligned,tiny6=tiny_scores(b.d),**solo)

def matched():
    df=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    prev=pd.read_csv(INDIVIDUAL/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    for key in ('tiny85','tiny107','tiny108','tiny109'):
        np.testing.assert_array_equal(df[key],prev.loc[df.query_index,key])
    clusters=original().set_index('query_index')
    np.testing.assert_array_equal(clusters.loc[df.query_index,'day'],df.day)
    assert len(df)==31292 and df.query_index.is_unique
    df['component']=clusters.loc[df.query_index,'component'].to_numpy()
    rows=[]
    for label,q in [*df.groupby('day'),('all',df),('early',df[df.day<3]),('late',df[df.day>2]),('contacts',df[df.n_contacts>0])]:
        groups=pd.MultiIndex.from_frame(q[['day','component']])
        for model,refs in [('tiny113',['tiny6','tiny85','tiny107','tiny108','tiny109']),('veto',['v102','v109'])]:
            for ref in refs:
                diff=q[model].to_numpy()-q[ref].to_numpy()
                c=ci(diff,np.ones(len(diff)),groups)
                cw=ci(diff,np.clip(q.pooled_odds.to_numpy(),.2,5.),groups)
                rows.append(dict(model=model,period=label,reference=ref,n=len(q),ndcg=q[model].mean(),ref_ndcg=q[ref].mean(),
                                 delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],weighted_delta=cw['mean'],
                                 wins=int((diff>0).sum()),losses=int((diff<0).sum())))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'matched.csv',index=False)
    print(result[result.period=='all'].to_string(index=False))

if __name__=='__main__':
    run('v113/verify.py',SPEC,variants,OUT,['veto','tiny113'])
    against(OUT,['veto','tiny113'])
    matched()
