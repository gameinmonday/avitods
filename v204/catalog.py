"""Preserve V201's ten and apply asymmetric pressure from suspected catalog peers."""
from v186.context import trial,digest,write,ROOT,np,pd
from v204.early import validate,anchor,prediction
from v204.rules import offsets
from v204.compare import against,cold
from v198.slate import rerank
OUT=ROOT/'results_v204/catalog'
NAMES=['directed','free','copy','dense','series']
ALL=['v201',*NAMES]
SPEC=dict(primary='directed',anchor='V201 follow',
    sources={p:digest(ROOT/p) for p in ['v201/sequence.py','v198/slate.py','v200/evaluate.py','v204/fit.py','v204/pairs.cpp',
             'v204/early.py','v204/rules.py','v204/screen.py','v204/compare.py','results_v204/proxy.json','results_v204/screen.csv','results_v204/segments.csv']},
    hypothesis='A newer or cheaper near-duplicate may reveal a catalog listing that remains overestimated. Estimate the likeness of a pair to staggered co-posts without targets. Seller identity cannot be observed.',
    proxy='Balanced regularized logistic regression on 48 features of titles and prices. Positive pairs 0 < time difference <= 40s. For each endpoint, corrupt the other endpoint by the nearest eligible item at least a day away in the same slate and same location. Two opposite folds on D0. Train D0 for D1, D0–1 for D2, D0–2 for D3–4. Gap uses D0 only.',
    development='Exploratory screen on D0–2 only. For pairs 90s to one day apart: residuals negative on every day for identical titles with proxy logit >=0, also for newer and cheaper peers at >=1.5. Directional rule had the largest early gain, but changing membership hurt direct contacts. Freeze membership for the primary.',
    rule='Both titles 4+ tokens with >=2 lexical tokens, same location and positive prices. Only change unseen items. Require 90s < posting gap <= one day. Subtract .2 for a matching normalized title if proxy logit >=0, another .1 if also has any cheaper peer at >=0. Subtract .15 each if there is a newer peer, a newer and cheaper peer, or >=2 peers in one time band (split at 1h), all at >=1.5. Cap .4. Compare quantized logits (0.05 units). Keep V201 first 10 items and rerank within those ten.',
    controls='Free unlocks the cutoff. Copy only uses the matching title rule with a .3 penalty and fixed ten. Dense uses a .3 penalty for two or more peers at >=2.5 in the same time band with no age limit. Series uses .3 on copies, .2 on equal price or newer cheaper and .15 on a corroborating second peer up to .4. Last two allow crossing the cutoff.',
    gate='Positive D0–2, D3 (3/5 groups), D4, late, all, weighted late/all vs V201. Inspect direct contact, D0-only transfer, masked histories if warranted. Dates reused.')
def apply(b,s,d):
    return dict(v201=s,directed=rerank(b,s,d['directed']),free=s+d['directed'],copy=rerank(b,s,d['copy']),dense=s+d['dense'],series=s+d['series'])
def score(b,a,z):
    s=prediction(b,a,z)
    d=offsets(b,a)
    write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int(np.sum(v!=0)),queries=int(np.logical_or.reduceat(v!=0,b.starts).sum())) for k,v in d.items()})
    return apply(b,s,d)
def gap(b,a,base):
    return apply(b,anchor(b,a,base),offsets(b,a,gap=True))
def verify():
    ref=pd.read_csv(OUT.parent/'screen_daily.csv').set_index(['term','mode','day'])
    got=pd.read_csv(OUT/'vs_v201.csv').set_index(['model','period'])
    for k in NAMES:
        for i in range(3):
            r=ref.loc[('directed' if k=='free' else k,'locked' if k in ['directed','copy'] else 'open',i)]
            g=got.loc[(k,str(i))]
            np.testing.assert_allclose([r.delta/r.n,r.contact/r.n],[g.delta,g.contacts_delta],atol=2e-14,rtol=0.)
if __name__=='__main__':
    validate()
    trial('v204/catalog.py',SPEC,OUT,score,ALL)
    against(OUT,NAMES)
    verify()
    cold(OUT,gap)
