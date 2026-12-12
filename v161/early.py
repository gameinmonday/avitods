"""Only D0–D2. Compare normalized top-16 gain and within-slate V150 softmax mass by age profile."""
from scipy.optimize import brentq
from v138.cache import dataset
from v151.context import ROOT,np,pd,current,PreparedNDCG

OUT=ROOT/'results_v161/early'

def one(day):
    assert day in range(3)
    b,a,z=dataset(day)
    score=current(b,a,z)[0]
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    mask=(m.ideal>0)&(b.sizes>=10)
    order=np.lexsort((b.d.item,-score,b.d.group))
    widths=np.minimum(b.sizes[mask],16)
    first=np.cumsum(widths)-widths
    ix=order[np.repeat(b.starts[mask]-first,widths)+np.arange(widths.sum())]
    actual=b.d.y[ix]/np.repeat(m.ideal[mask],widths)
    total=np.add.reduceat(actual,first)
    def expected(slope):
        val=np.exp(slope*score[ix])
        return val*np.repeat(total/np.add.reduceat(val,first),widths)
    slope=brentq(lambda x:score[ix]@(actual-expected(x)),.01,2.)
    rows=a[ix,:].astype(float)
    age=np.maximum(0.,rows[:,2]-.125)
    frac=age%1
    query_med=np.maximum(0.,rows[:,31]-.125)
    rel=(age+.25)/(query_med+.25)
    known=rows[:,8]>0
    speed=np.where(known,age*24-rows[:,10],np.nan)
    def bins(x,*cuts):return np.searchsorted(cuts,x)
    def bucket(x):return bins(x,.01,.05,.2,.5,1.,2.,5.,10.,30.,100.)
    def epoch(x):return bins(x,1/24.,.25,.5,1.,2.,3.,7.,14.,28.,31.,60.,90.,180.,365.,730.,1095.,1460.,1825.,2190.,2555.,2920.,3650.)
    def age_days(x):return bins(x,.5,2.,7.,30.,90.,365.)
    qage=age_days(query_med)
    stage=age_days(age)
    ratio=bucket(rel)
    rank=bins(rows[:,28],.01,.05,.20,.5,.8,.95,.99)
    exp=expected(slope)
    f=pd.DataFrame(dict(day=day,actual=actual,pred=exp,contact=(b.d.y[ix]==3)*3./np.repeat(m.ideal[mask],widths),
      epoch=epoch(age),age_q=stage*10+qage,age_rank=stage*10+rank,age_seen=epoch(age)*10+known,
      age_price=stage*10+bins(rows[:,23],.1,.25,.75,.9),age_requested=stage*10+bins(rows[:,9],0,2,10,50),
      hour=np.floor(frac*24),first_hour=np.minimum(np.floor(24*age),30),
      week=np.floor(age%7),month=np.floor(age%30),fortnight=np.floor(age%14),
      anniversary=bins(age%365,5,15,30,60,90,120,180,240,300,335,350,360)+(age>=365)*20,
      month_phase=np.floor(age%30)+30*bins(age,30,90,365),week_phase=np.floor(age%7)+7*bins(age,7,28,90,365),
      rel_age=ratio,youngest=rank,relative_q=ratio*10+qage,viewed=bins(speed,0,1,3,6,12,24,72,168,360,720,2160,8760,1e9),
      old_view=bins((age*24-rows[:,12]),-72,-24,-6,-1,0,1,6,24,72,168,720,1e9),
      activity=stage*10+bins(rows[:,12],1.,6.,24.,72.,168.)))
    print(day,slope,flush=True)
    return f

def main():
    frame=pd.concat([one(day) for day in range(3)],ignore_index=True)
    rows=[]
    for k in frame.columns[4:]:
        g=frame.groupby(k).agg(actual=('actual','sum'),pred=('pred','sum'),contacts=('contact','sum'),n=('pred','size'))
        g['z']=(g.actual-g.pred)/np.sqrt(g.pred)
        g['ratio']=g.actual/g.pred
        d=frame.groupby([k,'day'])[['actual','pred']].sum()
        g=g.join(((d.actual-d.pred)/np.sqrt(d.pred)).unstack('day')).reset_index().rename(columns={k:'bin'})
        g['feature']=k
        rows.append(g)
    out=pd.concat(rows)
    OUT.mkdir(exist_ok=True,parents=True)
    out.to_csv(OUT/'diagnostics.csv',index=False)
    print(out[out.pred>=20].sort_values('z',key=abs,ascending=False).round(2).head(32).to_string(index=False))
if __name__=='__main__':main()
