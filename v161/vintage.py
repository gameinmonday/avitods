"""V150 plus prior engagement with an offer already at least three months old at that view."""
from v151.context import ROOT,np,pd,write,digest,current,against,trial
OUT=ROOT/'results_v161/vintage'
NAMES=['established','single','repeated']
SPEC=dict(primary='established',anchor='V150 both',diagnostic=digest(ROOT/'v161/early.py'),
    hypothesis='Personal interest in a listing already long on the market may make its age less of a negative. This measures age at historical interaction, independent of time since the interaction and of neighbouring publication times.',
    development='V150 top 16, D0–D2, estimated item age at last view 90–365 d and over 365 d. Actual normalized mass 131.15/111.96 and 100.92/85.36. Both bins have positive residuals on each of the three days. Exploratory, many diagnostic groups inspected. No later days in the diagnostic.',
    rule='Require a positive item view count and a finite lag. Prior age in hours = 24 * age_days - 3 - lag_hours. Three hours is the observed common lower bound from V49. If prior age is over 90 days add .14. This is approximately half of log(1.17) divided by .56. Controls separate one and multiple views.',
    gate='Require positive early, D3 with at least three positive parts, D4, all, late, weighted all and late vs V150. Review direct contact contribution. Reused historical dates.')
def changes(a):
    lag=a[:,10].astype(float)
    age=24.*a[:,2].astype(float)-3.-lag
    ok=(a[:,8]>0)&np.isfinite(lag)&(lag>=0)&(age>90.*24.)
    bonus=.14*ok
    return dict(established=bonus,single=bonus*(a[:,8]==1),repeated=bonus*(a[:,8]>1))
def check():
    a=np.zeros((9,11))
    a[:,2]=[90.125,90.25,90.25,100.,100.,100.,120.,20.,365.]
    a[:,8]=[1,1,1,1,0,2,3,1,1]
    a[:,10]=[0,3,2,np.nan,24,96,12,12,-1]
    value=changes(a)
    np.testing.assert_array_equal(np.flatnonzero(value['established']),[2,5,6])
    np.testing.assert_array_equal(np.flatnonzero(value['single']),[2])
    np.testing.assert_array_equal(np.flatnonzero(value['repeated']),[5,6])
def scoring(b,a,z):
    base=current(b,a,z)[0]
    d=changes(a)
    np.testing.assert_array_equal(d['established'],d['single']+d['repeated'])
    valid=np.maximum.reduceat(b.d.y,b.starts)>0
    coverage={}
    for name,v in d.items():
        active=np.logical_or.reduceat(v!=0,b.starts)
        coverage[name]=dict(rows=int((v!=0).sum()),queries=int(active.sum()),eligible=int((valid&active).sum()))
    write(OUT/f'coverage_{b.d.name}.json',coverage)
    return {k:base+d[k] for k in NAMES}
def summarize():
    table=pd.read_csv(OUT/'vs_v150.csv')
    act=pd.read_csv(OUT/'actions_vs_v150.csv').drop(columns='day').groupby('name').sum()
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
    check()
    trial('v161/vintage.py',SPEC,OUT,scoring,NAMES)
    against(OUT,NAMES)
    summarize()
