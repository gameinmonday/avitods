"""Interpretable local price and attention residuals relative to archived lexical neighbors."""
from v240.build import FEATURES,read,np
def fields(b,a,x):
    assert x.shape==(len(a),len(FEATURES))
    m={k:x[:,i].astype(float) for i,k in enumerate(FEATURES)}
    p=np.nan_to_num(a[:,0].astype(float),nan=.01).clip(.001,.999)
    click=np.log(p/(1-p))
    avg=np.repeat(np.add.reduceat(click,b.starts)/b.sizes,b.sizes)
    logprice=np.log(np.maximum(1.,np.nan_to_num(a[:,1].astype(float))))
    center=click-avg
    value=m['value']
    diff=logprice-value
    dist=click-m['logit']
    rise=center-m['center']
    age=np.log1p(np.nan_to_num(a[:,2].astype(float)))-m['age']
    enough=(m['n']>=5)&(a[:,1]>0)
    certainty=(m['n']/(m['n']+5.))*np.minimum(1.,m['average']/.8)
    unseen=a[:,8]==0
    tight=enough&(m['average']>=.6)&(m['value_dev']<.4)
    local=logprice-np.log(np.maximum(1.,a[:,26]))
    return dict(**m,enough=enough,unseen=unseen,weight=certainty,tight=tight,diff=diff,dist=dist,rise=rise,logage=age,
                local=local,tier=local-diff,rarity=dist-rise,locality=m['location']>=.5)
def diagnostics(v):
    ok=v['enough'];stable=v['tight']
    close=v['maximum']>=.7
    residual=v['diff'];local=v['local'];tier=v['tier']
    price=v['value_pct'];click=v['logit_pct'];trend=v['center_pct']
    below=price<=.25;above=price>=.75;better=trend>=.75;worse=trend<=.25
    fresh=v['age_pct']<=.25;old=v['age_pct']>=.75
    cheap=local<-.35;expensive=local>.35
    premium=tier>.35;basic=tier<-.35
    exact=v['equal']>0
    sections=dict(common=(v['n']>=12),few=(v['n']<5)&(v['n']>=1),none=v['n']==0,
        identical=exact,dominant=v['equal']>.5,frequent=v['found']>=48,within=v['location']>=.5,
        same_query=v['query']>=.5,other_query=v['query']==0,copy=v['same_price']>=.5,
        cheap=below,dear=above,typical=~below&~above,low=click<=.25,high=click>=.75,
        weak=worse,strong=better,early=fresh,old=old,discount=residual<-.35,steep=residual>.35,
        deep=residual<-1.,extreme=residual>1.,ordinary=abs(residual)<=.15,
        premium=premium,basic=basic,cheap_premium=cheap&premium,dear_basic=expensive&basic,
        cheap_basic=cheap&basic,dear_premium=expensive&premium,
        cheap_strong=below&better,cheap_weak=below&worse,dear_strong=above&better,dear_weak=above&worse,
        discount_new=below&fresh,discount_old=below&old,typical_new=(~below&~above)&fresh,
        new_better=fresh&better,old_worse=old&worse,new_worse=fresh&worse,old_better=old&better,
        hot=(v['logit']>-1.5),cold=(v['logit']< -2.5),known=close,
        surprise=v['rise']>.65,lag=v['rise']<-.65,good_market=v['center']>.35,bad_market=v['center']<-.35,
        specialist=(v['center']<0)&better,overrated=(v['center']>0)&worse)
    cont={k:v[k].clip(-2.,2.) for k in ('diff','dist','rise','logage','local','tier','center','rarity')}
    cont.update({k:v[k] for k in ('maximum','average','location','value_dev','logit_dev','center_dev','age_dev',
                                     'value_pct','logit_pct','center_pct','age_pct','logit','age','value')})
    cont.update(count=np.log1p(v['n']),fresh_cut=np.minimum(v['logage'],0.),abs_price=abs(residual).clip(0,2),
                appeal=(v['rise']-residual).clip(-2,2),base_value=(v['center']+tier).clip(-2,2))
    yield 'available','support',v['unseen'],dict(enough=ok,stable=stable,none=v['n']==0,few=sections['few'])
    for k,take in [('usual',ok),('stable',stable),('diffuse',ok&~stable)]:
        yield k,'flag',take&v['unseen'],sections
        yield k,'slope',take&v['unseen'],cont
