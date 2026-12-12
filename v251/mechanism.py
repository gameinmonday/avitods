"""Decompose V240's contribution to the V251 contact difference, without any new policies."""
from v233.base import np,pd,read,dataset,PreparedNDCG
from v251.stack import OUT,PRIOR,freeze,changes,read as descriptors
from v240.rules import order

CODES = ["cheap_contact","dear_contact","other_up","other_down"]


def trace(day):
    b,a,_=dataset(4 if day=="gap" else int(day))
    s=read(day)
    delta=changes(a,descriptors(day))["demand"]
    new=-order(b,s,{"demand":delta})["demand"].astype(int)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    qid=m.group_ids[ok]
    file="gap_query.csv.gz" if day=="gap" else "per_query.csv.gz"
    prior=pd.read_csv(PRIOR["v240"][0]/file,float_precision="round_trip").set_index("query_index")
    np.testing.assert_allclose(m.per_query(-new)[ok],prior.loc[qid,"demand"],atol=2.e-15,rtol=0.)
    old=np.empty(len(s),int)
    old[np.lexsort((b.d.item,-s,b.d.group))]=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    i=np.flatnonzero((old!=new)&(b.d.y==3)&np.repeat(ok,b.sizes))
    x,y=old[i],new[i]
    assert np.all((x>=1)&(y>=1)&(x<10)&(y<10))
    assert np.all((x-y)*delta[i]>=0)
    weight=3./np.repeat(m.ideal,b.sizes)[i]
    effect=weight*(1./np.log2(2.+y)-1./np.log2(2.+x))
    role=np.where(delta[i]>0,"cheap_contact",np.where(delta[i]<0,"dear_contact",
                   np.where(x>y,"other_up","other_down")))
    rows=pd.DataFrame(dict(period=day,role=role,up=x>y,seen=a[i,8]>0,
        near=np.minimum(x,y)<3,distance=np.abs(x-y),gain=effect))
    return len(qid),rows


def main():
    freeze()
    stages={k:trace(k) for k in [*list("01234"),"gap"]}
    contact=pd.read_csv(OUT/"contacts.csv",dtype={"period":str},float_precision="round_trip")
    check=contact[(contact.reference=="v225")&(contact.model=="v240")].set_index("period")
    result=[]
    for period,days in [*[(k,[k]) for k in stages],("early",list("012")),("late",list("34")),
                        ("all",list("01234"))]:
        n=sum(stages[k][0] for k in days)
        t=pd.concat([stages[k][1] for k in days])
        assert n==check.at[period,"n"]
        assert abs(t.gain.sum()/n-check.at[period,"contact_delta"])<1.e-15
        assert t.up.sum()==check.at[period,"contact_up"]
        assert (~t.up).sum()==check.at[period,"contact_down"]
        for code in CODES:
            f=t[t.role==code]
            result.append(dict(period=period,role=code,n=n,contacts=len(f),positions=f.distance.sum(),
                 seen=f.seen.sum(),near=f.near.sum(),gain=f.gain.sum()/n,
                 gain_seen=f.loc[f.seen,"gain"].sum()/n,gain_near=f.loc[f.near,"gain"].sum()/n))
    t=pd.DataFrame(result)
    t.to_csv(OUT/"mechanism.csv",index=False)
    t[["gain","gain_seen","gain_near"]]*=1.e6
    print(t[t.period.isin(["all","late","gap"])].round(2).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
