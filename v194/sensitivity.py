"""Measure concentration of observed V194 gains under single-cluster removals."""
import numpy as np
from v194.common import original,pd,ROOT
from v194.interval import OUT
from v183.duplicate import OUT as BASE


def terms(f,period):
    a=f.groupby(['day','component']).delta.agg(['sum','size'])
    total=a['sum'].sum()
    N=len(f)
    active=a['sum'].abs()>1.e-14
    up=a['sum'].where(active&(a['sum']>0),0.).sort_values(ascending=False)
    down=a['sum'].where(active&(a['sum']<0),0.)
    estimate=(total-a['sum'])/(N-a['size'])
    residual=total-up.cumsum()
    critical=(np.flatnonzero(residual<=1e-14)[0]+1) if total>1.e-14 else 0
    return dict(period=period,queries=N,components=len(a),changed=int(active.sum()),delta=total/N,
                leave_min=estimate.min(),leave_max=estimate.max(),best_contribution=up.max()/N,
                worst_contribution=down.min()/N,winners_needed=int(critical),delta_minus_top3=residual.iloc[2]/N)


def main():
    a=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    baseline=pd.read_csv(BASE/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    a['delta']=a.following-baseline.loc[a.index,'expensive']
    a['component']=original().set_index('query_index').loc[a.index,'component']
    assert a[['delta','component']].notna().all().all()
    rows=[terms(f,p) for p,f in [('all',a),('early',a[a.day<3]),('late',a[a.day>=3]),('contacts',a[a.n_contacts>0]),*a.groupby('day')]]
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'sensitivity.csv',index=False)
    print(table.to_string(index=False))

if __name__=='__main__':main()
