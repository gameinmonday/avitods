"""Evaluate model suffix evidence only on early dates, without examining later outcomes."""
from scipy.optimize import brentq
from v138.cache import dataset
from v164.context import np,pd,current,PreparedNDCG
from v166.suffix import OUT

def early(day):
    assert day in (0,1,2)
    b,a,z=dataset(day)
    score=current(b,a,z)[0]
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    mask=m.ideal>0
    order=np.lexsort((b.d.item,-score,b.d.group))
    widths=np.minimum(b.sizes[mask],16)
    first=np.cumsum(widths)-widths
    ix=order[np.repeat(b.starts[mask]-first,widths)+np.arange(widths.sum())]
    actual=b.d.y[ix]/np.repeat(m.ideal[mask],widths)
    total=np.add.reduceat(actual,first)
    def expected(slope):
        val=np.exp(slope*score[ix])
        return val*np.repeat(total/np.add.reduceat(val,first),widths)
    slope=brentq(lambda x:score[ix]@(actual-expected(x)),.01,2.)
    codes=np.load(OUT/'train.npy',mmap_mode='r')[b.d.rows]
    kind,flag=divmod(codes,10)
    has_exact=np.logical_or.reduceat(flag==1,b.starts)
    has_rival=np.logical_or.reduceat(flag>=2,b.starts)
    compare=np.repeat(has_exact,b.sizes)
    data=pd.DataFrame(dict(day=day,query=b.d.group[ix],rival=np.repeat(has_rival,b.sizes)[ix],actual=actual,expected=expected(slope),viewed=a[ix,8]>0,
        contact=(b.d.y[ix]==3)*3./np.repeat(m.ideal[mask],widths),kind=kind[ix],flag=flag[ix]))
    print(day,slope,'exact slates',int((mask&has_exact).sum()),'mixed slates',int((mask&has_exact&has_rival).sum()),flush=True)
    return data.loc[compare[ix]]

def main():
    f=pd.concat([early(i) for i in range(3)])
    rows=[]
    for part,frame in [('all',f),('unseen',f[~f.viewed]),('named',f[f.kind==1]),('named_mixed',f[(f.kind==1)&f.rival]),('named_simple',f[(f.kind==1)&~f.rival]),('chip',f[f.kind==2]),('other',f[f.kind==3])]:
        for key,fl in [('exact',[1]),('absent',[2]),('partial',[3]),('longer',[4]),('conflict',[5]),('incomplete',[2,3]),('wrong',[2,3,4,5]),('number_missing',[0])]:
            g=frame[frame.flag.isin(fl)]
            actual=g.actual.sum();expected=g.expected.sum()
            rows.append(dict(group=part,condition=key,queries=g['query'].nunique(),rows=len(g),actual=actual,expected=expected,
                ratio=actual/expected if expected>0 else np.nan,contacts=g.contact.sum(),
                **{f'delta_{d}':(g.actual-g.expected)[g.day==d].sum() for d in range(3)}))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'early.csv',index=False)
    print(result.round(2).to_string(index=False))
if __name__=='__main__':main()
