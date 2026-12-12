"""Exact decomposition of NDCG edits into changes of cumulative utility at k=1..10."""
from v194.common import np,pd,dataset,current,PreparedNDCG,gap_data
from v194.compare_views import OUT as first,changes as first_change
from v195.double import OUT as second,changes as second_change
from v196.scarcity import OUT as third,changes as third_change
from pathlib import Path


def prefix(b,m,s):
    rank=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    order=np.lexsort((b.d.item,-s,b.d.group))
    ok=m.ideal>0
    q=np.repeat(np.arange(len(ok)),b.sizes)
    use=(rank<10)&ok[q]
    arr=np.zeros((len(ok),10))
    arr[q[use],rank[use]]=m.y[order[use]]
    return np.stack((arr,3.*(arr==3)),axis=2)[ok].cumsum(axis=1)/m.ideal[ok,None,None]


def report(b,a,base,m,key):
    ref=prefix(b,m,base)
    disc=1./np.log2(2.+np.arange(10))
    weight=-np.diff(np.r_[disc,0])
    rows=[]
    for out,change in [(first,first_change),(second,second_change),(third,third_change)]:
        vals=change(b,a)
        if key=='gap':expected=pd.read_csv(out.parent/'gap/full.csv').set_index('model')
        else:expected=pd.read_csv(out/'vs_v183.csv',dtype={'period':str}).query('period==@key').set_index('model')
        for k,d in vals.items():
            D=prefix(b,m,base+d)-ref
            delta=D*weight[None,:,None]
            assert abs(np.sum(delta.mean(axis=0)[:,0])-expected.loc[k,'delta'])<1.e-13
            for i in range(10):
                dd=delta[:,i,:]
                rows.append(dict(folder=out.name,day=key,model=k,rank=i+1,n=len(dd),
                        gain=dd[:,0].sum(),contacts=dd[:,1].sum(),wins=int((dd[:,0]>1.e-14).sum()),
                        losses=int((dd[:,0]<-1.e-14).sum())))
    return rows

def study(day):
    if day=='gap':
        b,a,_,m,base,_=gap_data()
    else:
        b,a,z=dataset(day)
        base=current(b,a,z)[0]
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    return report(b,a,base,m,str(day))

if __name__=='__main__':
    rows=[]
    for day in [0,1,2,3,4,'gap']:
        rows.extend(study(day))
        print(day,flush=True)
    t=pd.DataFrame(rows)
    for out in [first,second,third]:
        f=t[t.folder==out.name].drop(columns='folder')
        f.to_csv(out/'prefix.csv',index=False)
    t['band']=np.select([t['rank']==1,t['rank']<=3,t['rank']<10],['a1','b23','c49'],'d10')
    t['period']=np.select([t.day=='gap',t.day.isin(['3','4'])],['gap','late'],'early')
    print(t.groupby(['model','period','band']).gain.sum().unstack().round(3).to_string())
