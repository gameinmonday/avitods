"""D0→4 transfer, including paired effects relative to V198."""
from v197.check import check,gapbase
from v199.middle import OUT,NAMES,options,terms,rerank,codes,ci,np,pd,original
from v186.context import dataset,PreparedNDCG
def transfer():
    b,a,_=dataset(4)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    base=gapbase(b,a)
    old,shifts=terms(b,a,codes()[b.d.rows])
    v198=m.per_query(rerank(b,base,old))[ok]
    group=original().set_index('query_index').loc[m.group_ids[ok],'component'].to_numpy()
    ref=pd.read_csv(OUT.parent/'gap/full.csv').set_index('model')
    rows=[]
    for k in NAMES:
        r=m.per_query(rerank(b,base,old+shifts[k]))[ok]
        assert abs(r.mean()-ref.at[k,'ndcg'])<1e-14
        delta=r-v198
        info=ci(delta,np.ones(len(delta)),group)
        rows.append(dict(model=k,n=len(delta),ndcg=r.mean(),v198=v198.mean(),delta=delta.mean(),
                 low95=info['ci95'][0],high95=info['ci95'][1],wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    t=pd.DataFrame(rows)
    t.to_csv(OUT.parent/'gap/vs_v198.csv',index=False)
    print(t.to_string(index=False))
if __name__=='__main__':
    check(199,options,OUT)
    transfer()
