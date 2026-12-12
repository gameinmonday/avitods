"""Compare action mass with the frozen V150 softmax on D0-2 only."""
from v162.parse import OUT,np,pd
from v151.context import current,PreparedNDCG
from v138.cache import dataset


def probe(day):
    assert day in (0,1,2)
    b,a,z=dataset(day)
    score=current(b,a,z)[0]
    v=np.load(OUT/'train.npy',mmap_mode='r')[b.d.rows]
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    mass=b.d.y/np.repeat(m.ideal.clip(1.),b.sizes)
    p=np.exp(.55*score)
    expected=p*np.repeat(np.add.reduceat(mass,b.starts)/np.add.reduceat(p,b.starts),b.sizes)
    active=np.flatnonzero((v>0)&(a[:,8]==0)&np.repeat(m.ideal>0,b.sizes))
    alternate=np.repeat(np.logical_or.reduceat((v&8)>0,b.starts),b.sizes)
    return pd.DataFrame(dict(day=day,code=v[active],slate=b.d.group[active],has_choice=alternate[active],
                             actual=mass[active],expected=expected[active],resid=mass[active]-expected[active]))


if __name__=='__main__':
    f=pd.concat([probe(i) for i in range(3)],ignore_index=True)
    q=f.groupby(['code','has_choice'])
    table=q[['actual','expected','resid']].sum()
    table['slates']=q.slate.nunique()
    table=table.join(f.groupby(['code','has_choice','day']).resid.sum().unstack())
    table.to_csv(OUT/'early.csv')
    print(table.round(2).to_string())
