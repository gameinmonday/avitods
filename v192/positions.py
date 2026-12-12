"""Audit where V192 changes each contribution, including D0→4."""
from v192.choice import Backtest,fit,inputs,history,current,adjustments,dataset,pd,np,ROOT,OUT
from v191.gap import replay,PreparedNDCG
def explain(b,base,deltas,day):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    n=(m.ideal>0).sum()
    order=np.lexsort((b.d.item,-base,b.d.group))
    position=np.arange(len(order))-np.repeat(b.starts,b.sizes)
    g=np.repeat(np.arange(len(b.starts)),b.sizes)
    data=[]
    for name,d in deltas.items():
        ref=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
        ok=m.ideal>0
        if day!='gap':np.testing.assert_array_equal(m.per_query(base+d)[ok],ref.loc[m.group_ids[ok],name])
        k=np.flatnonzero(d[order]<0)
        left=order[k];right=order[k+1]
        assert np.all(d[right]>0) and np.all(g[left]==g[right])
        pos=position[k]
        factor=(m.discount[pos]-np.r_[m.discount,0][pos+1])/m.ideal[g[left]].clip(min=1)
        op=factor*((b.d.y[right]==1).astype(int)-(b.d.y[left]==1).astype(int))
        co=factor*((b.d.y[right]==3).astype(int)-(b.d.y[left]==3).astype(int))*3
        assert abs(np.sum(op+co)/n-(m.mean(base+d)-m.mean(base)))<1e-14
        for p in range(10):
            sel=p==pos
            data.append(dict(model=name,day=day,rank=p+1,n=n,count=sel.sum(),wins=((op+co)[sel]>0).sum(),losses=((op+co)[sel]<0).sum(),open=op[sel].sum(),contact=co[sel].sum(),gain=(op+co)[sel].sum()))
    return data
def main():
    data=[]
    for day in [1,2,3,4,'gap']:
        kept=[0] if day=='gap' else list(range(min(day,3)))
        records=[]
        for i in kept:
            b,a,z=dataset(i);base=current(b,a,z)[0]
            records.append(history(b,a,base,inputs(b)[0]))
        if day=='gap':b,a,base=replay()
        else:
            b,a,z=dataset(day)
            base=current(b,a,z)[0]
        d=adjustments(b,a,base,inputs(b,day=='gap'),fit(records))
        data.extend(explain(b,base,d,day))
    t=pd.DataFrame(data)
    t.to_csv(OUT/'by_rank.csv',index=False)
    for k in ['pair_choice','open_guard']:
        f=t[t.model==k]
        print(k)
        print(f.pivot(index='rank',columns='day',values='gain').round(3))
        print(f[f.day!='gap'].groupby('rank')[['count','wins','losses','open','contact']].sum().round(3))
if __name__=='__main__':main()
