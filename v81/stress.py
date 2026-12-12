"""Reuse the identical v79 masks. Run the two time limits together, then the smooth and V79 controls."""
from unittest.mock import patch
from v81.window import changes,OUT as trial,ROOT,np,pd,write,json,NAMES
from v79 import stress as stress79
OUT=ROOT/'results_v81/stress'
def pair(day,source,shares,prev,models):
    archived=source.copy()
    left,right=models
    archived['recent_budget']=source[left]
    archived['retained_reference']=source[right]
    def edits(b,a):
        deltas={k:[] for k in models}
        for h in stress79.s40.CUTS:
            x=a.copy()
            x[(a[:,8]>0)&(a[:,10]<h),8]=0
            ds,old=changes(b.d.group,x)
            ds['v79']=old
            for k in models:deltas[k].append(ds[k])
        return deltas[left],deltas[right],[]
    with patch.object(stress79,'price_changes',side_effect=edits):
        frames,*_=stress79.matched(day,archived,shares,prev)
    return {k:x[['day','query_index','component','n_contacts','pooled_odds','v67','recent_budget','retained_reference']].rename(columns={'recent_budget':left,'retained_reference':right}) for k,x in frames.items()}
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    prev=pd.read_csv(stress79.previous_stress.OUT/'summary.csv',float_precision='round_trip')
    source=stress79.original()
    old=pd.read_csv(stress79.OUT/'summary.csv',float_precision='round_trip')
    vals=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip')
    source=source.merge(vals[['query_index','day','v79']+NAMES],on=['query_index','day'],validate='1:1')
    np.testing.assert_array_equal(source.recent_budget,source.v79)
    shares=np.array(json.loads((stress79.previous_stress.OUT/'report.json').read_text())['fractions'])
    samples={}
    for day in [3,4]:
        a=pair(day,source,shares,prev,('last_day','two_days'))
        b=pair(day,source,shares,prev,('smooth','v79'))
        for k in a:
            x,y=a[k],b[k]
            np.testing.assert_array_equal(x.query_index,y.query_index)
            np.testing.assert_array_equal(x.v67,y.v67)
            x[['smooth','v79']]=y[['smooth','v79']]
            row=old[(old.scenario==k)&(old.period==f'day{day}')&(old.ref=='v67')].iloc[0]
            np.testing.assert_allclose([x.v79.mean(),x.v67.mean()],[row.ndcg,row.reference],atol=2e-15,rtol=0)
            samples.setdefault(k,[]).append(x)
    rows=[]
    for k,frames in samples.items():
        f=pd.concat(frames,ignore_index=True)
        for period,x in [('day3',frames[0]),('day4',frames[1]),('late',f),('contacts',f[f.n_contacts>0])]:
            rows.extend(stress79.compare(x,k,period,NAMES,['v67','v79']))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'summary.csv',index=False)
    write(OUT/'recipe.json',dict(source='v79.stress.matched',masks=stress79.u.SPEC['seeds'],shares=shares.tolist(),cutoffs=stress79.s40.CUTS,checks='Full history identical to all controls. Mixed v67 + v79 equal to v79/stress for both days and all 6 scenarios.'))
    print(out[(out.scenario=='test_mix')&(out.period=='late')].to_string(index=False))
if __name__=='__main__':main()
