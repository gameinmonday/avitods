"""Paired gains against released baselines, and additive decomposition over the two new signals."""
from v149.reference import ROOT,np,pd,ci,original,write
from v150.intent import OUT
def main():
    f=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    f['component']=original().set_index('query_index').loc[f.query_index,'component'].to_numpy()
    def append(path,name,key):
        ref=pd.read_csv(ROOT/path/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
        np.testing.assert_array_equal(f.v109,ref.loc[f.query_index,'v109'])
        f[name]=ref.loc[f.query_index,key].to_numpy()
    append('results_v142/combined','v142','purpose')
    append('results_v146/calibration','v146','separate')
    append('results_v149/opaque','strong','strong')
    rows=[];contributions=[]
    for period,g in [*f.groupby('day'),('all',f),('early',f[f.day<3]),('late',f[f.day>=3]),('contacts',f[f.n_contacts>0])]:
        labels=pd.MultiIndex.from_frame(g[['day','component']])
        for k in ['v3','blend99','v15','v109','v142','v146','rental','strong']:
            d=(g.both-g[k]).to_numpy()
            c=ci(d,np.ones(len(d)),labels)
            rows.append(dict(period=period,ref=k,n=len(g),candidate=g.both.mean(),baseline=g[k].mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],
              weighted=np.average(d,weights=g.pooled_odds.clip(.2,5.)),wins=int((d>1e-14).sum()),losses=int((d< -1e-14).sum())))
        # Two-feature Shapley values average both application orders.
        r=((g.rental-g.v146)+(g.both-g.strong))/2
        s=((g.strong-g.v146)+(g.both-g.rental))/2
        delta=g.both-g.v146
        np.testing.assert_allclose(s+r,delta,atol=1e-14,rtol=0)
        contributions.append(dict(period=period,n=len(g),rental=r.mean(),compatibility=s.mean(),total=delta.mean(),
                   joint_changes=int(((s.abs()>1e-14)&(r.abs()>1e-14)).sum()),interaction=(g.both-g.strong-g.rental+g.v146).mean()))
    pd.DataFrame(rows).to_csv(OUT/'paired.csv',index=False)
    pd.DataFrame(contributions).to_csv(OUT/'components.csv',index=False)
    diff=f.both-f.v146
    totals=diff.groupby(f.day).agg(['sum','size'])
    lo=(diff.sum()-totals['sum'])/(len(f)-totals['size'])
    write(OUT/'leave_day_out.json',dict(delta_after_excluding_day={str(k):float(v) for k,v in lo.items()}))
    print(pd.DataFrame(contributions).to_string(index=False))
if __name__=='__main__':main()
