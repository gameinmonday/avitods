"""Diagnostic at near-ties using pairwise linear gain and exact DCG discounts on D0–2."""
from v194.common import np,pd,dataset,current,PreparedNDCG
from v196.history import side,OUT


def contributions(b,a,z):
    assert int(b.d.name)<3
    k=16
    s=current(b,a,z)[0]
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    rows=np.repeat(np.arange(len(b.starts)),b.sizes)
    eligible=m.ideal>0
    rank=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    ix=np.lexsort((b.d.item,-s,b.d.group))
    rank=rank[np.argsort(ix)]
    ix=ix[(rank[ix]<k)&eligible[rows[ix]]]
    at=np.full((len(b.starts),k),-1)
    at[rows[ix],rank[ix]]=ix
    L,R=np.triu_indices(k,1)
    take=L<10
    L,R=L[take],R[take]
    left,right=at[eligible][:,L],at[eligible][:,R]
    keep=right>=0
    i,j=left[keep],right[keep]
    disc=np.where(np.arange(k)<10,1./np.log2(2.+np.arange(k)),0.)
    y=(b.d.y[i].astype(float)-b.d.y[j])/m.ideal[rows[i]]
    gain=y*(disc[rank[i]]-disc[rank[j]])
    distance=s[i]-s[j]
    assert (distance>=0).all()
    d=side(b,a)
    x=np.tanh(d['log']/.25)
    v=d['bias'];w=d['weighted'];known=d['seen']>0
    vals=dict(scarce=x*v,known=x*v*known,other=x*v*~known,gap=x*(v-w),
              gap_known=x*(v-w)*known,gap_other=x*(v-w)*~known,
              near=x*v*np.exp(-np.abs(d['log'])),limited=x*v*(d['elapsed']>=48),
              frequent=x*v*(d['n']>=16),side=-x*np.sign(d['balance'])*known,
              sum=x*(.10*v+.60*(v-w)),plain=x*w)
    stats=[]
    for bandwidth in [.05,.15,.4]:
        kernel=np.exp(-distance/bandwidth)
        kernel=kernel/(1.+kernel)**2/bandwidth
        delta=np.bincount(i,weights=gain*kernel,minlength=len(s))-np.bincount(j,weights=gain*kernel,minlength=len(s))
        for name,signal in vals.items():
            pos=d['pos']
            effects=np.bincount(rows[pos],weights=signal*delta[pos],minlength=len(b.starts))
            stats.append(dict(day=b.d.name,bw=bandwidth,key=name,est=effects.sum(),var=effects@effects))
    return stats

if __name__=='__main__':
    t=pd.DataFrame([row for day in range(3) for row in contributions(*dataset(day))])
    t.to_csv(OUT/'local.csv',index=False)
    m=t.groupby(['key','bw'])[['est','var']].sum()
    print((m.est/np.sqrt(m['var'])).unstack('bw').round(3))
