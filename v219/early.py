"""Exploratory diagnostics on D0–2 only, on V209's top sixteen."""
from v219.prepare import OUT,KINDS,FLAGS,load,check,np,pd,ROOT
from v204.early import diag
from v204.rules import offsets as directed
from v210.against import current
from v138.cache import dataset
def graph(b,gap=False):
    if gap:
        assert b.d.name=='4'
        return load('gap')
    return load('train')[b.d.rows]
def has(x,key,flag='any'):
    return (x[:,KINDS.index(key)]&(1<<FLAGS.index(flag)))!=0
def clean(b,a,gap=False):
    # Existing V102 penalty uses nearest non-tied posting time, conditional
    # on the very nearest time itself being nonzero.
    p='test' if b.d.name=='test' else 'train'
    t=np.load(ROOT/f'v2/cache/offer_shape_{p}.npy',mmap_mode='r')[b.d.rows,0]
    sec=np.expm1(np.nan_to_num(t.astype(float),nan=12.))*60.
    was_burst=(sec>0)&(sec<90)
    prev=directed(b,a,gap)['directed']!=0
    return was_burst,prev
def day(d):
    assert d<=2
    b,a,z=dataset(d)
    s=current(b,a,z)
    ix,effect=diag(b,a,s)
    x=graph(b)[ix]
    old,direct=clean(b,a);old=old[ix];direct=direct[ix]
    unseen=a[ix,8]==0
    rows=[]
    for name in KINDS:
        for mode,ok in [('all',unseen),('extra',unseen&~direct),('clear',unseen&~direct&~old)]:
            for flag in ['any','many','high','very','newer','cheaper','freshcheap','same','copy','weak']:
                if mode=='extra' and flag!='any':continue
                mask=has(x,name,flag)&ok
                if mask.any():rows.append(dict(day=d,term=name,mode=mode,flag=flag,**effect(mask)))
    print('done',d,len(rows),flush=True)
    return rows
def aggregate(df):
    cols=['term','mode','flag']
    t=df.drop(columns='day').groupby(cols).sum()
    t['z']=t.delta/np.sqrt(t.qvar)
    t['ratio']=t.obs/t.expected
    return t.join(df.pivot(index=cols,columns='day',values='delta'))
if __name__=='__main__':
    check()
    df=pd.DataFrame([r for d in range(3) for r in day(d)])
    df.to_csv(OUT/'daily.csv',index=False)
    t=aggregate(df)
    t.to_csv(OUT/'early.csv')
    g=t.reset_index()
    print(g.query('mode in ("all","clear") and flag=="any"').round(2).to_string(index=False))
    good=g[(g.expected>=10)&(g[0]*g[1]>0)&(g[0]*g[2]>0)]
    print(good.drop_duplicates('n').sort_values('z').iloc[np.r_[0:18,-7:0]].round(2).to_string(index=False))
