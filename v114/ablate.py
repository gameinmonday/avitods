"""Measure the incremental value of post-V3 decisions after the full V109 composition."""
import json
from v111.contacts import against
from v105.history import anchor,ROOT,write,run,np,pd
from v109.verify import OUT as V109,forecasts,heads,swap
from v28.common import restore
from v19.bench import array
from v19.offer import components
from v21.fatigue import variants as fatigue
from v30.fresh import signals
from v39.rewrite import variants as rewrite
from v40.implicit import variants as implicit
from v45.catalog import variants as catalog
from v59.rediscovery import signal
from v27.uncertainty import ci
from scipy.stats import t
OUT=ROOT/'results_v114/remove'
NAMES=['phrase','exchange','repeated','batch','revisit','pairs','fresh','rewrite','related','catalog','rediscovery','budget','seconds']
SPEC=dict(anchor='V109 veto',primary='all 13 layer removals are diagnostic',
          rule='Remove one additive contribution at a time after all decisions are frozen. The V6 one percent contribution stays. Cancelled exchanges remain cancelled. Disabling repeats removes V21 plus V25 dampening, leaving other features including past displays inside V109 unchanged. Do not interpret this as retraining without the feature.',
          intervals='Clustered on the historical same-date repeat graph. Apply two-sided 13-way Bonferroni within each period and weight scheme. Dates repeatedly used for previous decisions.',
          gate='Require early, both late dates and 3 D3 folds, pooled and late positive, weighted late and pooled positive. Stress and embargo required. The simultaneous interval measures evidence, not an unbiased holdout.')
def decompose(b,a,base,v):
    z,w,w102=anchor(b,a,base,v)
    ph=forecasts(b,V109).astype(float)
    ref=swap(b,b.v12,[heads(b).mean(0)],1)
    cancel=np.add.reduceat(ph.prod(1)*np.sign(ref-b.v12),b.starts)<=0
    veto=np.repeat(cancel,b.sizes)*(b.v12-ref)
    w109=w102+veto
    v27,v24,v25,ratio,*_=restore(b)
    u=components(a,array(b,'offer_shape','v2/cache'))
    v21=fatigue(b,base)['selective']
    v22=v21+u['bulk']+u['revisit']
    active=ratio<1
    pair=np.where(active,v24-v22,0.)
    rep=v21-base+np.where(active,0.,v25-v22)
    assert np.isfinite(v27).all()
    np.testing.assert_allclose(base+pair+rep+u['bulk']+u['revisit'],v27,rtol=0,atol=2e-15)
    parts=dict(phrase=b.v12-b.blend99,exchange=ref-b.v12+veto,repeated=rep,batch=u['bulk'],revisit=u['revisit'],
         pairs=pair,fresh=signals(a)['fresh'],rewrite=rewrite(b,a,base)['retain'],
         related=implicit(b,a,base)['implicit'],catalog=catalog(b,a,base)['catalog'],
         rediscovery=signal(b,a)['affordable'],budget=w-z,seconds=w102-w)
    assert list(parts)==NAMES
    restored=b.blend99.copy()
    for delta in parts.values():restored+=delta
    np.testing.assert_allclose(restored,w109,atol=4e-15,rtol=0)
    return dict(v67=z,v81=w,v102=w102,v109=w109),parts
def variants(b,a,base,v):
    anchors,parts=decompose(b,a,base,v)
    return {**anchors,**{'drop_'+k:anchors['v109']-d for k,d in parts.items()}}
def summary():
    from v79.stress import original
    slates=original().set_index('query_index')
    data=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    np.testing.assert_array_equal(slates.loc[data.query_index,'day'],data.day)
    data['component']=slates.loc[data.query_index,'component'].to_numpy()
    rows=[]
    for period,q in [('all',data),('early',data[data.day<3]),('late',data[data.day>=3]),('contacts',data[data.n_contacts>0])]:
        g=pd.MultiIndex.from_frame(q[['day','component']])
        for k in NAMES:
            d=(q.v109-q['drop_'+k]).to_numpy()
            row=dict(layer=k,period=period,n=len(q),benefit_count=int((d>1e-14).sum()),cost_count=int((d< -1e-14).sum()))
            for prefix,w in [('',np.ones(len(q))),('shifted_',q.pooled_odds.to_numpy().clip(.2,5.))]:
                stat=ci(d,w,g);low,high=stat['ci95'];df=stat['clusters']-1
                r=(high-low)*.5*t.ppf(1-.025/len(NAMES),df)/t.ppf(.975,df)
                row.update({prefix+n:a for n,a in dict(gain=stat['mean'],low=low,high=high,lower13=stat['mean']-r,upper13=stat['mean']+r).items()})
            rows.append(row)
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/'incremental.csv',index=False)
    print(tab[tab.period=='all'][['layer','gain','lower13','upper13','shifted_gain']].sort_values('gain',ascending=False).to_string(index=False))
if __name__=='__main__':
    names=['drop_'+k for k in NAMES]
    run('v114/ablate.py',SPEC,variants,OUT,names)
    against(OUT,names)
    summary()
