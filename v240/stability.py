"""Descriptive sensitivity to individual categories, query texts and support drift."""
import numpy as np
import pandas as pd
from v240.build import ROOT,raw,read
from v240.rules import changes
OUT=ROOT/'results_v240/stability'

def index(part):
    group=raw('g',part)
    ix=np.r_[0,np.flatnonzero(group[1:]!=group[:-1])+1]
    np.testing.assert_array_equal(group[ix],np.arange(len(ix)))
    category=raw('X',part)[ix,3].astype(int)
    query=np.load(ROOT/f'nn_cache/{part}_query.npy',mmap_mode='r')[ix]
    return pd.DataFrame(dict(day=raw('day',part)[ix],category=category,query=query),index=group[ix])

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    file='per_query.csv.gz'
    t=pd.read_csv(ROOT/f'results_v240/order/{file}',float_precision='round_trip').set_index('query_index')
    r=pd.read_csv(ROOT/f'results_v225/stack/{file}',float_precision='round_trip').set_index('query_index').loc[t.index]
    values=index('train').loc[t.index].copy()
    np.testing.assert_array_equal(values.day,t.day)
    values['delta']=t.demand-r.memory
    values['weight']=t.pooled_odds.clip(.2,5.)
    values['wins']=values.delta>1.e-14
    values['losses']=values.delta< -1.e-14
    gap=pd.read_csv(ROOT/'results_v240/order/gap_query.csv.gz',float_precision='round_trip').set_index('query_index')
    cold=values.loc[gap.index].copy()
    cold['delta']=gap.demand-gap.v225
    cold['wins']=cold.delta>1.e-14
    cold['losses']=cold.delta< -1.e-14
    assert (cold.day==4).all()
    results=[]
    details=[]
    for name,f in [*values.groupby('day'),('all',values),('early',values[values.day<3]),
                   ('late',values[values.day>=3]),('gap',cold)]:
        for column in ['category','query']:
            groups=f.groupby(column)
            g=groups.agg(n=('delta','size'),total=('delta','sum'),delta=('delta','mean'),
                         wins=('wins','sum'),losses=('losses','sum')).sort_values('n',ascending=False)
            g['omit']=(f.delta.sum()-g.total)/(len(f)-g.n)
            centered=g.total-g.n*f.delta.mean()
            se=np.sqrt((centered@centered)*len(g)/(len(g)-1))/len(f)
            row=dict(period=name,group=column,n=len(f),groups=len(g),delta=f.delta.mean(),cluster_se=se,
                     omit_min=g.omit.min(),omit_max=g.omit.max(),wins=(g.total>1.e-14).sum(),losses=(g.total< -1.e-14).sum())
            for count in [1,3,5]:
                other=f[~f[column].isin(g.index[:count])]
                row[f'except_{count}_common']=other.delta.mean()
            results.append(row)
            if column=='category':
                details.extend(g.reset_index().assign(period=name).to_dict('records'))
    report=pd.DataFrame(results)
    report.to_csv(OUT/'omit.csv',index=False)
    pd.DataFrame(details).to_csv(OUT/'category.csv',index=False)
    print(report[report.period.isin(['all','late','gap'])].to_string(index=False))
    summaries=[]
    for key in ['0','1','2','3','4','gap','test']:
        test=key=='test'
        part='test' if test else 'train'
        ix=slice(None) if test else np.flatnonzero(raw('day')==int('4' if key=='gap' else key))
        a=np.zeros((len(raw('g',part)[ix]),9),dtype=np.float32)
        x=raw('X',part)
        for j in [1,8]:a[:,j]=x[ix,j]
        features=read(key)
        d=changes(a,features)['demand']
        g=raw('g',part)[ix]
        start=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
        if test:
            v=np.load(ROOT/'results_v225/decision/memory/scores.npy')
        else:
            from v233.base import read as prior
            v=prior(key)
        order=np.lexsort((raw('item',part)[ix],-v,g))
        pos=np.arange(len(v))-np.repeat(start,np.diff(np.r_[start,len(v)]))
        rank=np.empty_like(pos)
        rank[order]=pos
        active=(rank>=1)&(rank<10)
        keep=np.lexsort((raw('item',part)[ix],-(v+d),g,~active))
        old=order[active[order]]
        new=keep[:len(old)]
        assert (g[old]==g[new]).all()
        changed=old[old!=new]
        summaries.append(dict(period=key,rows=len(v),queries=len(start),support=(features[:,0]>=5).mean(),
            active_rows=active.sum(),up=(d[active]>0).mean(),down=(d[active]<0).mean(),
            changed_rows=len(changed),changed_queries=len(np.unique(g[changed])),
            share=len(np.unique(g[changed]))/len(start)))
    support=pd.DataFrame(summaries)
    support.to_csv(OUT/'coverage.csv',index=False)
    print(support.to_string(index=False))

if __name__=='__main__':run()
