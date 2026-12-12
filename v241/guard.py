"""Chronological guards for independent rearrangements of V240 places 2–10."""
from v233.base import ROOT,write,digest,np
from v237.diagnose import forecasts
from v240.build import read
from v240.rules import changes
from v241.blocks import proposals,risk,apply
from v241.compare import run
OUT=ROOT/'results_v241/guard'
NAMES=['demand','direct','double','conditional','majority']
SPEC=dict(primary='direct',alternatives=NAMES,anchor='V225, and separately V240 demand',
    inputs={k:digest(ROOT/k) for k in ('v237/diagnose.py','v240/peers.cpp','v240/build.py',
          'v240/rules.py','v241/blocks.py','v241/early.py','v241/compare.py','results_v241/early/summary.csv')},
    rule='Keep all V240 grade changes. Decompose each proposed permutation into disjoint contiguous blocks. Use three V6 forecasts of expected contact gain and loss with actual rank discounts per block. Revert a block to V225 iff all three predict more losses than gains.',
    controls='double: require a factor of two with a two-seed majority. conditional: use P(contact|action) for each row and require unanimity. majority: reject by simple majority.',
    development='Early D0–2 only. Direct unanimous raised net NDCG from +152.58 to +178.22 x 1e-6 while retaining a contact increase of +8.88. Conditional unanimous had a larger increase but weaker contacts. Double was ahead on each early day with just one denied contact. Majority had highest pooled contact gain.',
    gate='Assess incremental gains above V240 for early, D3 (3/5 groups), D4, late, all, weighted late/all, D0-to-D4 and contacts. Reused dates.')

def variants(plan,hp):
    ratios=risk(plan,hp)
    q=ratios['direct']
    veto=dict(direct=(q>1).all(0),double=(q>2).sum(0)>=2,
              conditional=(ratios['conditional']>1).all(0),majority=(q>1).sum(0)>=2)
    return dict(demand=plan.proposal,**{k:apply(plan,v) for k,v in veto.items()}),veto

def score(b,a,s,gap=False):
    key='gap' if gap else str(b.d.name)
    plan=proposals(b,s,changes(a,read(key))['demand'])
    candidates,veto=variants(plan,forecasts(b,gap))
    write(OUT/f'coverage_{key}.json',dict(blocks=plan.n,positions=len(plan.ix),
            rejected={k:dict(blocks=int(v.sum()),rows=int(v[plan.labels].sum())) for k,v in veto.items()}))
    return candidates

if __name__=='__main__':run('v241/guard.py',SPEC,OUT,score,NAMES)
