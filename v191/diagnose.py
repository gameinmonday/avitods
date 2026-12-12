"""Estimate how much the ideal DCG normalization mutes the impact of a contact."""
from v186.context import dataset,heads,current,ROOT,np,pd,PreparedNDCG
from scipy.optimize import brentq
OUT=ROOT/'results_v191/diagnostic'
def discounted(events):
    h=np.r_[0,np.cumsum(1./np.log2(2+np.arange(10)))]
    return h[events.clip(0,10)]
def counterfactual(b,idx):
    # Compute gain if the same engaged row had been one or the other action.
    y=b.d.y
    assert (y[idx]>0).all()
    g=np.repeat(np.arange(len(b.starts)),b.sizes)[idx]
    count=np.add.reduceat((y>0).astype(int),b.starts)[g]
    c=np.add.reduceat((y==3).astype(int),b.starts)[g]-(y[idx]==3).astype(int)
    return 1/(discounted(count)+2*discounted(c)), 3/(discounted(count)+2*discounted(c+1))
def activity(day):
    assert day in (0,1,2)
    b,a,z=dataset(day)
    base=current(b,a,z)[0]
    p=heads(b).mean(0)
    ratio=p[:,2]/p[:,1:].sum(1).clip(min=1e-10)
    r=np.lexsort((b.d.item,-base,b.d.group));rank=np.empty_like(r)
    rank[r]=np.arange(len(r))-np.repeat(b.starts,b.sizes)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    y=b.d.y
    actual=y/np.repeat(m.ideal.clip(min=1),b.sizes)
    mass=np.add.reduceat(actual,b.starts)
    def soft(k):
        x=np.exp(k*base);return x*np.repeat(mass/np.add.reduceat(x,b.starts),b.sizes)
    k=brentq(lambda v: (actual-soft(v))@base,.01,2)
    pred=soft(k)
    idx=np.flatnonzero(y>0);f,h=counterfactual(b,idx)
    assert np.allclose(actual[idx],np.where(y[idx]==3,h,f))
    extra=np.zeros(len(y));extra[idx]=h-f
    basec=np.zeros(len(y));basec[idx]=f
    known=(a[:,8]>0)
    counts=np.add.reduceat(known.astype(int),b.starts)
    n=np.repeat(counts,b.sizes)
    frame=pd.DataFrame(dict(day=day,action=y>0,contact=y==3,expected=(y>0)*ratio,gain=actual,gain_m=pred,contactgain=(y==3)*actual,extra=extra,basemass=basec,lift=extra*(y==3),expected_lift=extra*ratio))
    masks=dict(all=y>=0,top10=rank<10,below=rank>=10,
       viewed=known,unviewed=~known,single=a[:,8]==1,twice=a[:,8]==2,multiple=a[:,8]>=3,one_anchor=(n==1)&known,alternative=(n>0)&~known,noseen=n==0,
       little_history=a[:,9]<=2,large_history=a[:,9]>=50,nohistory=a[:,7]==0,unknown=a[:,5]==0,
       young=(a[:,2]<2),old=(a[:,2]>60),newest=(a[:,28]<.1),oldest=(a[:,28]>.9),
       budget=abs(a[:,14])<.15,expensive=a[:,14]>1.0,cheaper=a[:,14]<-1.,price1=a[:,23]<.10,price9=a[:,23]>.90,
       query_high=a[:,19]>.3,query_low=a[:,19]<.1,rank_low=rank>24,one=rank==0,anchorhigh=ratio>.075,anchorvery=ratio>.15)
    for seen in [0,1]:
        for j in [1,3,7,10]:
            masks[f'high{j}_{seen}']=(known==seen)&(ratio>.01*j)
    def report(key,use):
        t=frame[use]
        row=dict(day=day,feature=key,n=len(t),k=k)
        row.update(t.drop(columns='day').sum().to_dict())
        return row
    return [report(k,v) for k,v in masks.items()]
def main():
    t=pd.DataFrame([r for day in range(3) for r in activity(day)])
    OUT.mkdir(exist_ok=True,parents=True)
    t.to_csv(OUT/'events.csv',index=False)
    print(t.groupby('day').k.mean())
    x=t.groupby('feature').sum()
    print(pd.DataFrame(dict(a=x.action,c=x.contact,pct=x.contact/x.action,forecast=x.expected/x.action,total=x.gain,err=x.gain-x.gain_m,rel=x.gain/x.gain_m,contact=x.contactgain,lift=x.lift,e_lift=x.expected_lift,extra=x.extra/x.basemass)).round(3).to_string())
if __name__=='__main__':main()
