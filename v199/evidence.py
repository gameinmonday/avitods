"""Price gradients for titles repeated in exactly one order, inside the existing V183 shortlist."""
from scipy.optimize import brentq
from v186.context import current,ROOT,np,pd,dataset,PreparedNDCG
from v197.cache import codes
from v187.permuted import changes
from v183.duplicate import shifts,WORDS
OUT=ROOT/'results_v199/evidence'
def flags(b,a,x):
    part='test' if b.d.name=='test' else 'train'
    w=np.load(WORDS/f'signatures_{part}.npy',mmap_mode='r')[b.d.rows,0]
    prior=shifts(b,a,w)['expensive']
    family=changes(b,a,x)
    clear=(a[:,8]==0)&(a[:,1]>0)&(prior==0)&(family['reordered']==0)
    # V187 required several different original word orders. Isolate identical
    # word sequences that are missed by both V183 and V187 reordered.
    f=pd.DataFrame(dict(g=b.d.group,bag=x[:,1],seq=x[:,0],price=a[:,1],ctr=a[:,0],age=a[:,2],known=a[:,8]))
    gr=f.groupby(['g','bag'],sort=False)
    n=gr.price.transform('size').to_numpy()
    lo=gr.price.transform('min').to_numpy();hi=gr.price.transform('max').to_numpy()
    one=(x[:,1]!=0)&(n>1)&(gr.seq.transform('nunique').to_numpy()==1)
    cost=(a[:,1]>lo)&(lo>0)
    groups=dict(raw_pair=one&(n==2),raw_large=one&(n>=3),long_pair=one&(n==2)&(w!=0),
                short_pair=one&(n==2)&(w==0),short_large=one&(n>=3)&(w==0))
    alt=dict(other_stems=family['stems']<0,other_measure=family['measure']<0)
    context=dict(older=a[:,2]>gr.age.transform('min').to_numpy(),popular=a[:,0]==gr.ctr.transform('max').to_numpy(),
                 modest=(a[:,1]<=2*lo),seen=gr.known.transform('max').to_numpy()>0)
    return dict(clear=clear,cost=cost,groups=groups,alt=alt,context=context,same=lo==hi,minimal=(a[:,1]==lo)&(lo<hi),family=family['reordered'])
def one(day):
    assert day in (0,1,2)
    b,a,z=dataset(day)
    s=current(b,a,z)[0]
    d=flags(b,a,codes()[b.d.rows])
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    pos=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    idx=np.lexsort((b.d.item,-s,b.d.group))[pos<10]
    first,n=np.unique(b.d.group[idx],return_index=True,return_counts=True)[1:]
    y=b.d.y[idx]/np.repeat(np.maximum(1,m.ideal),n)
    mass=np.add.reduceat(y,first)
    score=(s+d['family'])[idx]
    def mean(k):
        e=np.exp(k*score)
        return e*np.repeat(mass/np.add.reduceat(e,first),n)
    mu=mean(brentq(lambda k:(y-mean(k))@score,.05,1.5))
    rows=[]
    def add(group,name,take):
        use=(d['clear']&take)[idx]
        q=np.add.reduceat(np.where(use,y-mu,0.),first)
        rows.append(dict(day=day,group=group,trait=name,n=use.sum(),actual=y[use].sum(),expected=mu[use].sum(),d=q.sum(),var=q@q))
    for group,mask in d['groups'].items():
        add(group,'common',mask&d['same'])
        add(group,'minimum',mask&d['minimal'])
        add(group,'above',mask&d['cost'])
        for name,flag in d['context'].items():
            for value in (0,1):add(group,name+'_'+str(value),mask&d['cost']&(flag==value))
    for group,mask in d['alt'].items():add(group,'above',mask)
    return rows
if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame([r for day in range(3) for r in one(day)])
    t.to_csv(OUT/'early.csv',index=False)
    keys=['group','trait']
    x=t.groupby(keys)[['n','actual','expected','d','var']].sum()
    x['z']=x.d/np.sqrt(x['var'])
    x=x.join(t.pivot(index=keys,columns='day',values='d'))
    x.to_csv(OUT/'summary.csv')
    print(x[x.expected>15].sort_values('z',key=abs,ascending=False).head(18).round(3).to_string())
