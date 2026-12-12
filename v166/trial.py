"""Compare two forms of model mismatch in slates containing a matching number and suffix."""
from v164.context import ROOT,np,pd,trial,against,current,write,digest
from v166.suffix import OUT,check,build
NAMES=['variant','number','conflict']
SPEC=dict(primary='variant',anchor='V161 repeated',sources={k:digest(ROOT/k) for k in ('v166/suffix.py','v166/early.py','v164/context.py')},
    hypothesis='The query specifies one named suffix after a numeric core. If at least one title has that exact pair, a title missing the core, or specifying a conflicting suffix for the same core, may be less relevant.',
    development='Only D0–2 labels via v166.early. The normalized gains for titles without the numeric core were 22.91 vs 33.78 under V161 top-16 softmax, for an incompatible suffix 3.26 vs 6.03. Both below forecast on each of three days. Bare models, partial suffixes, longer suffixes and single-letter CPU and other codes had no consistent evidence for a penalty.',
    rule='Require an exact number and named suffix elsewhere in this slate. Exclude previously viewed items. Apply -.28 for missing number or incompatible suffix. No adjustment for uncertain qualifiers, longer and shorter matching prefixes, or a different unrequested field. Separate controls use the same coefficient. No brand-list or price requirement.',
    gate='Positive D0–2, D3, 3+ of 5 D3 subsets, D4, overall, late, weighted overall and late. Check direct contacts. Historical dates reused.')
def adjustments(b,a,codes):
    kind,flag=divmod(codes,10)
    explicit=kind==1
    support=np.logical_or.reduceat(explicit&(flag==1),b.starts)
    allowed=explicit&(a[:,8]==0)&np.repeat(support,b.sizes)
    numeric=-.28*(allowed&(flag==0))
    incompatible=-.28*(allowed&(flag==5))
    return dict(variant=numeric+incompatible,number=numeric,conflict=incompatible)
def scoring(b,a,z):
    base=current(b,a,z)[0]
    codes=np.load(OUT/'train.npy',mmap_mode='r')[b.d.rows]
    updates=adjustments(b,a,codes)
    eligible=np.maximum.reduceat(b.d.y,b.starts)>0
    coverage={}
    for name,d in updates.items():
        support=np.logical_or.reduceat(d!=0,b.starts)
        coverage[name]=dict(rows=int((d!=0).sum()),queries=int(support.sum()),eligible=int((support&eligible).sum()))
    write(OUT/f'coverage_{b.d.name}.json',coverage)
    return {name:base+d for name,d in updates.items()}
def verify():
    from types import SimpleNamespace
    check()
    b=SimpleNamespace(starts=np.array([0,7,9,11]),sizes=np.array([7,2,2,2]))
    x=np.zeros((13,9));x[6,8]=2
    y=adjustments(b,x,np.array([11,12,13,14,15,10,10,10,15,21,25,31,30],dtype=np.uint8))
    np.testing.assert_array_equal(np.flatnonzero(y['variant']),[4,5])
    np.testing.assert_array_equal(np.flatnonzero(y['number']),[5])
    np.testing.assert_array_equal(np.flatnonzero(y['conflict']),[4])
def direct():
    table=pd.read_csv(OUT/'vs_v161.csv')
    act=pd.read_csv(OUT/'actions_vs_v161.csv').drop(columns='day').groupby('name').sum()
    act['direct_contact_delta']=act.weighted_contacts/act.n
    act['direct_open_delta']=act.weighted_opens/act.n
    checks={}
    for k in NAMES:
        t=table[table.model==k].set_index('period')
        np.testing.assert_allclose(act.loc[k,'direct_contact_delta']+act.loc[k,'direct_open_delta'],t.loc['all','delta'],atol=1.e-14,rtol=0)
        tests={s:bool(t.loc[s,'delta']>1.e-14) for s in ['early','3','4','all','late']}
        tests.update({'weighted_'+s:bool(t.loc[s,'weighted_delta']>1.e-14) for s in ['all','late']})
        wins=int((t.loc[t.index.str.startswith('d3_'),'delta']>1.e-14).sum())
        tests['folds']=wins>=3
        checks[k]=dict(fold_wins=wins,checks=tests,passed=all(tests.values()))
    act.to_csv(OUT/'direct.csv')
    write(OUT/'gates.json',checks)
if __name__=='__main__':
    verify()
    if not (OUT/'train.npy').is_file():build()
    trial('v166/trial.py',SPEC,OUT,scoring,NAMES)
    against(OUT,NAMES)
    direct()
