"""Model which of two engaged listings becomes a contact, within the same slate."""
from v186.context import ROOT,np,pd,PreparedNDCG,dataset,heads,current,write
from v191.value import odds
OUT=ROOT/'results_v192/pairs'
LABELS=['prior','priority','pctr','logprice','pricerank','promo','premium','round','common','budget','close','free','young','age','agepos','return','count','recent','focus','cat','agecat','first','complete','trigram','digit','caps','title','flat','samebrand','terms','titleprice']
def ordered_pairs(b,limit=False):
    y=b.d.y
    contacts=np.flatnonzero(y==3)
    s=np.repeat(np.arange(len(b.starts)),b.sizes)[contacts]
    r=b.sizes[s]
    row=np.repeat(b.starts[s]-r.cumsum()+r,r)+np.arange(r.sum())
    src=np.repeat(contacts,r)
    take=y[row]==1
    row=row[take];src=src[take]
    gg=np.repeat(s,r)[take]
    np.testing.assert_array_equal(b.d.group[src],b.d.group[row])
    assert np.all(y[src]==3) and np.all(y[row]==1)
    n=np.bincount(gg)
    m=PreparedNDCG(b.d.group,b.d.item,y)
    weight=(2./m.ideal[gg])/n[gg]
    return src,row,gg,weight
def values(b,a,idx,base,offset):
    x=a[idx].astype(float)
    part='test' if b.d.name=='test' else 'train'
    text=np.load(ROOT/f'cache/text_{part}.npy',mmap_mode='r')[b.d.rows[idx]].astype(float)
    ctx=np.load(ROOT/f'cache/context_{part}.npy',mmap_mode='r')[b.d.rows[idx]].astype(float)
    logp=np.log1p(x[:,1]);logp_diff=(logp-x[:,26]).clip(-3,3)
    viewed=np.log1p(x[:,8])
    budget=np.nan_to_num(x[:,14]).clip(-3,3)
    lag=np.nan_to_num(x[:,10],nan=1.e6)
    catlag=np.nan_to_num(x[:,12],nan=1.e6)
    cols=np.column_stack([offset[idx]+3.7,base[idx]/2.,x[:,0]*4.,(logp-8.)/2.,x[:,23],logp_diff<-.65,logp_diff>.65,
       x[:,1]%1000==0, np.sqrt(x[:,41]),budget*.5, np.isfinite(x[:,14])&(abs(budget)<.15),x[:,1]==0,
       x[:,2]<2,(np.log1p(x[:,2])-4.)/2., x[:,28],x[:,8]>0,viewed,np.exp(-lag/48.),x[:,11],np.log1p(x[:,9])/3.,np.exp(-catlag/48.),
       text[:,14],text[:,19],text[:,22],text[:,6],text[:,4],text[:,1]/50.,text[:,18],text[:,26],ctx[:,1],ctx[:,10]])
    assert len(LABELS)==cols.shape[1]
    return np.nan_to_num(cols).clip(-3,3)
def history(b,a,base,offset):
    src,row,g,w=ordered_pairs(b)
    x=values(b,a,src,base,offset)-values(b,a,row,base,offset)
    return x,g,w
def diagnostic(day):
    assert day in (0,1,2)
    b,a,z=dataset(day)
    base=current(b,a,z)[0]
    x,g,w=history(b,a,base,odds(b))
    q=np.unique(g)
    print(day,'pairs',len(g),'queries',len(q),'total_weight',w.sum(),flush=True)
    stats=[]
    for name,d in zip(LABELS,x.T):
        per=np.bincount(g,weights=w*d)[q]
        stats.append(dict(day=day,name=name,n=len(q),nonzero=(per!=0).sum(),positive=(per>0).sum(),negative=(per<0).sum(),delta=per.sum(),ss=per@per))
    return stats
if __name__=='__main__':
    t=pd.DataFrame([row for day in range(3) for row in diagnostic(day)])
    OUT.mkdir(parents=True,exist_ok=True)
    t.to_csv(OUT/'early.csv',index=False)
    m=t.groupby('name')[['n','nonzero','positive','negative','delta','ss']].sum()
    m['z']=m.delta/np.sqrt(m.ss.clip(lower=1e-8))
    print(m.join(t.pivot(index='name',columns='day',values='delta')).sort_values('z',key=abs,ascending=False).round(3).to_string())
