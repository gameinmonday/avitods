"""Check cross-category audience contradictions and overcredit for explicit double matches."""
from types import SimpleNamespace
from v162.parse import OUT,OPPOSITE,STAGE,FAR,COMPATIBLE,NEAR,EXPLICIT,MORPH,pymorphy3
from v151.context import ROOT,write,digest,current,np,pd,trial,against
from v138.cache import OUT as CACHE
from evaluate import group_starts

NAMES=['selective','conflict','redundant']
SPEC=dict(primary='selective',anchor='V150 both',lexicon=dict(morph=pymorphy3.__version__,dict=MORPH.dictionary.meta['source_revision']),
    source={p:digest(ROOT/p) for p in ['v151/context.py','v162/parse.py','v162/probe.py','v34/style.py']},
    hypothesis='Audience has separate age and sex dimensions. Opposite sex is adverse evidence. Exact agreement on both axes may be overrewarded relative to unmarked offers. Ignore bare stage disagreement and protect consistent age to height translation.',
    development='D0-2 only. Target / IDCG mass on unviewed opposite-sex listings with no other conflict was 2.43 versus 7.95 expected under softmax(.55 V150); exact same stage and sex without cross-unit match 1092.54 vs 1204.19. Both residuals negative on each day. Stage alone and approximate size conflicts not reliable.',
    rule='Unviewed listings only. If an explicitly compatible alternative is available, charge .35 for opposite explicit sex. When a neutral alternative exists, charge .10 for redundant explicit agreement on both axes unless cross-unit size matches. Missing or ambiguous forms receive no penalty.',
    controls='Separate the two deductions. Fixed before scoring late dates.',
    gate='Positive early, D3 with 3/5 parts, D4, late, all, weighted late and all vs V150. Nonnegative direct contact effect. Then stress and gap. Historical dates reused.')


def changes(b,a,raw):
    unseen=a[:,8]==0
    def any_(mask):
        return np.repeat(np.logical_or.reduceat(mask,b.starts),b.sizes)
    fit=any_((raw&COMPATIBLE)>0)
    plain=any_(raw==0)
    wrong=(raw&OPPOSITE)>0
    exact=((raw&EXPLICIT)>0)&((raw&NEAR)==0)
    assert not np.any((raw&(STAGE|FAR)>0)&exact)
    conflict=-.35*(unseen&wrong&fit)
    redundant=-.10*(unseen&exact&plain)
    return dict(selective=conflict+redundant,conflict=conflict,redundant=redundant)


def calc(b,a):
    part='test' if b.d.name=='test' else 'train'
    raw=np.load(OUT/f'{part}.npy',mmap_mode='r')[b.d.rows]
    updates=changes(b,a,raw)
    for d in updates.values():
        assert not np.any((d!=0)&(a[:,8]>0))
    return updates


def coverage(b,d):
    return {k:dict(rows=int((v!=0).sum()),queries=int(np.logical_or.reduceat(v!=0,b.starts).sum())) for k,v in d.items()}


def score(b,a,z):
    base=current(b,a,z)[0]
    d=calc(b,a)
    write(OUT/f'coverage_{b.d.name}.json',coverage(b,d))
    return {k:base+v for k,v in d.items()}


def fixtures():
    b=SimpleNamespace(starts=np.arange(0,12,4),sizes=np.full(3,4))
    a=np.zeros((12,9));a[4,8]=1
    raw=np.array([1,40,0,2,1,56,8,0,1,0,4,0],np.uint8)
    x=changes(b,a,raw)
    np.testing.assert_array_equal(np.flatnonzero(x['selective']),[0,1])
    assert x['selective'][0]==-.35 and x['selective'][1]==-.10


def test_coverage():
    def col(k):
        return np.load(ROOT/f'cache/{k}_test.npy',mmap_mode='r')
    g,d,a=map(col,['g','day','X'])
    checks={}
    for day in np.unique(d):
        ix=np.flatnonzero(d==day)
        starts=group_starts(g[ix])
        b=SimpleNamespace(d=SimpleNamespace(name='test',rows=ix),starts=starts,sizes=np.diff(np.r_[starts,len(ix)]))
        checks[str(day)]=coverage(b,calc(b,a[ix]))
    write(OUT/'coverage_test.json',checks)


def audit():
    metrics=pd.read_csv(OUT/'vs_v150.csv',float_precision='round_trip')
    actions=pd.read_csv(OUT/'actions_vs_v150.csv',float_precision='round_trip')
    direct=[]
    for label,g in [*actions.groupby('day'),('early',actions[actions.day<3]),('late',actions[actions.day>=3]),('all',actions)]:
        t=g.drop(columns='day').groupby('name').sum()
        t['opens']=t.weighted_opens/t.n
        t['contacts']=t.weighted_contacts/t.n
        t['period']=str(label)
        delta=metrics[metrics.period==str(label)].set_index('model').loc[t.index,'delta']
        np.testing.assert_allclose(t.opens+t.contacts,delta,rtol=0,atol=2e-15)
        direct.append(t.reset_index())
    tab=pd.concat(direct)
    tab.to_csv(OUT/'direct.csv',index=False)
    checks={}
    for k in NAMES:
        q=metrics[metrics.model==k].set_index('period')
        status={p:bool(q.loc[p,'delta']>1e-14) for p in ['early','3','4','late','all']}
        status.update({p+'_weighted':bool(q.loc[p,'weighted_delta']>1e-14) for p in ['all','late']})
        n=int((q.loc[q.index.str.startswith('d3_'),'delta']>1e-14).sum())
        status['folds']=n>=3
        status['contacts']=bool(tab[(tab.name==k)&(tab.period=='all')].contacts.iloc[0]>=-1e-14)
        checks[k]=dict(criteria=status,fold_wins=n,passed=all(status.values()))
    write(OUT/'gate.json',checks)


if __name__=='__main__':
    if not (CACHE/'manifest.json').is_file():
        raise RuntimeError('Build the frozen V138 forecasts first.')
    fixtures()
    test_coverage()
    trial('v162/trial.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
    audit()
