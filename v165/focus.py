"""V161 + separate residuals for single and repeated views in a concentrated category."""
from v164.context import ROOT,np,pd,write,digest,current,against,trial
OUT=ROOT/'results_v165/focus'
NAMES=['focus','repeat','once']
SPEC=dict(primary='focus',anchor='V161 repeated',diagnostic=digest(ROOT/'v165/early.py'),
    development='D0–D2, return_x_share_peer codes 24 and 14. Multiple views: observed mass 124.35 vs 91.60 expected, positive all days. One view: 115.58 vs 132.12, negative all days. Exploratory diagnostics with many comparisons.',
    hypothesis='When four fifths of all other views are in this category, one viewed item might just be part of a comparison list. Repeated views there suggest a short list.',
    rule='Require 0 < item_views < category_views <= total_views, lag for category present. Among views of other listings require strictly more than 80 percent in category. Add .20 to repeated views, subtract .10 from one view. Separate controls. Uses only one row per listing.',
    gate='Require positive pooled D0–2, D3 with at least three positive parts, D4, all, late, weighted all and late vs V161. Check contacts. Historical dates reused.')
def changes(a):
    all_,own,cat=a[:,7:10].astype(float).T
    valid=(own>0)&(cat>own)&(all_>=cat)&np.isfinite(a[:,12])&np.isfinite(all_)
    on=valid&(5.*(cat-own)>4.*(all_-own))
    repeat=.20*(on&(own>1))
    once=-.10*(on&(own==1))
    return dict(focus=repeat+once,repeat=repeat,once=once)
def check():
    a=np.zeros((10,13))
    a[:,7:10]=[[11,1,9],[11,1,10],[12,2,10],[12,2,11],[12,0,12],[6,6,6],[4,2,5],[4,2,4],[10,2,10],[np.nan,np.nan,np.nan]]
    a[8,12]=np.nan
    c=changes(a)
    np.testing.assert_array_equal(c['focus'],[0,-.10,0,.20,0,0,0,.20,0,0])
    np.testing.assert_array_equal(c['repeat']*c['once'],0)
def scoring(b,a,z):
    base=current(b,a,z)[0]
    d=changes(a)
    np.testing.assert_array_equal(d['focus'],d['repeat']+d['once'])
    valid=np.maximum.reduceat(b.d.y,b.starts)>0
    coverage={}
    for name,v in d.items():
        active=np.logical_or.reduceat(v!=0,b.starts)
        coverage[name]=dict(rows=int((v!=0).sum()),queries=int(active.sum()),eligible=int((valid&active).sum()))
    write(OUT/f'coverage_{b.d.name}.json',coverage)
    return {k:base+d[k] for k in NAMES}
def summarize():
    table=pd.read_csv(OUT/'vs_v161.csv')
    act=pd.read_csv(OUT/'actions_vs_v161.csv')
    checks={};reports=[]
    for k in NAMES:
        t=table[table.model==k].set_index('period')
        sub=act[act.name==k]
        for period,a in [('early',sub[sub.day<3]),('late',sub[sub.day>=3]),('all',sub),*[(str(day),v) for day,v in sub.groupby('day')]]:
            v=a.drop(columns=['day','name']).sum()
            op=v.weighted_opens/v.n
            co=v.weighted_contacts/v.n
            np.testing.assert_allclose(co+op,t.loc[period,'delta'],atol=1.e-14,rtol=0)
            reports.append(dict(model=k,period=period,opens=op,contacts=co,open_slots=int(v.open_slots),contact_slots=int(v.contact_slots)))
        tests={s:bool(t.loc[s,'delta']>1.e-14) for s in ['early','3','4','all','late']}
        tests.update({'weighted_'+s:bool(t.loc[s,'weighted_delta']>1.e-14) for s in ['all','late']})
        wins=int((t.loc[t.index.str.startswith('d3_'),'delta']>1.e-14).sum())
        tests['folds']=wins>=3
        checks[k]=dict(fold_wins=wins,checks=tests,passed=all(tests.values()))
    pd.DataFrame(reports).to_csv(OUT/'direct.csv',index=False)
    write(OUT/'gates.json',checks)
if __name__=='__main__':
    check()
    trial('v165/focus.py',SPEC,OUT,scoring,NAMES)
    against(OUT,NAMES)
    summarize()
