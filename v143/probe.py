"""Preliminary diagnostic only on days 0-2. No access to the late labels."""
from v143.signal import np,pd,context,OUT
from v138.cache import dataset,PreparedNDCG
from scipy.optimize import minimize_scalar


def probe(day):
    assert day in (0,1,2)
    b,a,z=dataset(day)
    d=pd.DataFrame(context(b,a))
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    d=d[d.trusted&(m.ideal[d.group]>0)].copy()
    i=d.pos.to_numpy()
    y=b.d.y/np.repeat(m.ideal.clip(1),b.sizes)
    mass=np.add.reduceat(y,b.starts)
    def predicted(t):
        s=np.exp(t*z)
        return s*np.repeat(mass/np.add.reduceat(s,b.starts),b.sizes)
    beta=minimize_scalar(lambda x:-y[i]@np.log(predicted(x)[i]),bounds=(0.,2.),method='bounded').x
    d['true']=y[i]
    d['forecast']=predicted(beta)[i]
    d['day']=day
    d['group']=b.d.group[i]
    d['difference']=d.ratio-d.before
    d['shift']=d.difference.abs()
    print(day,len(d),d.group.nunique(),d[d.changed].group.nunique(),beta,flush=True)
    return d


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.concat([probe(i) for i in (0,1,2)])
    d['residual']=d.true-d.forecast
    d=d[~d.seen].copy()
    d['movement']=d.difference*d.activity
    reports=[]
    d["bucket"]=pd.cut(d.share,[-1,0,.02,.1,.3,.6,1.])
    q=d.groupby(["changed","repeat","bucket"],observed=True)
    rs=q[["true","forecast","residual"]].sum().join(d.groupby(["changed","repeat","bucket","day"],observed=True).residual.sum().unstack())
    rs.to_csv(OUT/"repeat.csv");print(rs.round(2))
    for k,x in [('changed',d[d.mixed&d.changed]),('unchanged',d[d.mixed&~d.changed]),
                ('changed away',d[d.mixed&d.changed&(d.activity<0)]),('changed toward',d[d.mixed&d.changed&(d.activity>0)])]:
        for feature in ['difference','contrast']:
            bins=[-np.inf,-.25,-.05,-.005,.005,.05,.25,np.inf]
            for cut,frame in x.groupby(pd.cut(x[feature],bins),observed=True):
                reports.append(dict(context=k,feature=feature,cut=str(cut),n=frame.group.nunique(),
                    gain=frame.true.sum(),expected=frame.forecast.sum(),resid=frame.residual.sum(),
                    **{f'd{j}':frame.residual[frame.day==j].sum() for j in range(3)}))
    result=pd.DataFrame(reports);OUT.mkdir(parents=True,exist_ok=True)
    result.to_csv(OUT/'diagnostic.csv',index=False)
    print(result[(result.feature=='difference')|((result.feature=='contrast')&(result.context=='changed'))].round(2).to_string(index=False))


if __name__=='__main__':main()
