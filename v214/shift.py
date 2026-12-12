"""Poststratify fixed OOF gains to observed category-history support in unlabeled test queries."""
from v214.stability import frame,load,ROOT,np,pd,OUT
from v27.uncertainty import ci
VERSIONS=[(211,'profiles',['balanced','level','personal','guard','history']),(214,'order',['between','first','level','balanced'])]
def attrs(part):
    info=frame(part)
    g=load('g',part)
    start=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    age=np.minimum.reduceat(np.nan_to_num(load('X',part)[:,12],nan=np.inf),start)
    # Same 24-hour boundaries as V200. Missing category views form a separate
    # state only when the display has no usable history at all.
    bands=np.searchsorted([24.,48.,72.,96.],age,side='right')
    info['mix']=info.mixed.astype(int)
    info['binary']=np.where(info.mixed,1+info.recent.astype(int),0)
    info['age']=np.where(info.mixed,1+bands,0)
    info['known_age']=np.where(info.mixed,1+bands+5*info.some_blank.astype(int),0)
    assert np.isfinite(age[info.mixed]).all()
    return info
def main():
    train=attrs('train')
    test=attrs('test')
    table=[];cells=[];by_cat=[]
    comp=pd.read_csv(ROOT/'results_v21/audit/clusters.csv.gz').set_index('query_index')
    for period,rows in [('all',train),('active',train[train.day>0]),('late',train[train.day>=3])]:
        estimates={}
        for key in ['mix','binary','age','known_age']:
            source=rows[key].value_counts(normalize=True)
            dest=test[key].value_counts(normalize=True)
            assert set(dest.index)<=set(source.index)
            ratio=dest.reindex(source.index,fill_value=0.)/source
            estimates[key]=rows[key].map(ratio)
            for k,v in ratio.items():
                cells.append(dict(period=period,scheme=key,cell=int(k),train_share=source.loc[k],test_share=dest.get(k,0.),ratio=v))
        for version,folder,names in VERSIONS:
            q=pd.read_csv(ROOT/f'results_v{version}/{folder}/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
            q=q[q.index.isin(rows.index)].copy()
            q['component']=comp.loc[q.index,'component']
            q['category']=rows.loc[q.index,'category']
            groups=pd.MultiIndex.from_frame(q[['day','component']])
            for name in names:
                delta=q[name]-q.v209
                if period=='all':
                    for c,f in q.groupby('category'):
                        x=delta.loc[f.index]
                        if np.max(np.abs(x))<1.e-14:continue
                        by_cat.append(dict(version=version,model=name,category=int(c),n=len(f),contribution=x.sum()/len(q),wins=int((x>1.e-14).sum()),losses=int((x< -1.e-14).sum())))
                for key,weights in estimates.items():
                    w=weights.loc[q.index].to_numpy()
                    c=ci(delta.to_numpy(),w,groups)
                    table.append(dict(version=version,model=name,period=period,scheme=key,n=len(q),delta=delta.mean(),
                               weighted=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],weight_min=w.min(),weight_max=w.max()))
    OUT.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(cells).to_csv(OUT/'shift_cells.csv',index=False)
    pd.DataFrame(by_cat).to_csv(OUT/'category.csv',index=False)
    data=pd.DataFrame(table)
    data.to_csv(OUT/'shift.csv',index=False)
    print(data.query("version==214 and model=='between'")[['period','scheme','delta','weighted','low95','high95','weight_min','weight_max']].round(7).to_string(index=False))
if __name__=='__main__':main()
