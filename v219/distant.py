"""Distant triangles: an older or newer candidate links to two nearby peers."""
from v219.rules import shifts,has,graph,np
def distant(x,unseen):
    # Strong pair more than a day apart. A third, weakly matched peer
    # corroborates it via a trusted same-day edge.
    far=has(x,'far_fold','high')
    # A weaker tie to a cheaper item, backed by an independent co-post pair.
    faint=has(x,'faint','cheaper')
    # Control without the connection between the two neighbours.
    many=has(x,'longgap','many')
    triad=shifts(x,unseen)['triad']
    remote=-.15*(far&unseen)
    cheap=-.10*(faint&unseen)
    return dict(remote=remote,faint=cheap,uncoupled=-.05*(many&unseen),mixed=np.minimum(np.minimum(remote,cheap),triad))
def screen():
    from v219.early import dataset,current,diag,pd,check,OUT
    from v210.against import rerank,middle,observe,PreparedNDCG
    check()
    rows=[]
    for d in range(3):
        b,a,z=dataset(d)
        s=current(b,a,z)
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=m.ideal>0
        base=observe(b,m,ok,s)
        x=graph(b)
        for k,v in distant(x,a[:,8]==0).items():
            for mode,scores in [('locked',rerank(b,s,v)),('middle',middle(b,s,v))]:
                delta=observe(b,m,ok,scores)-base
                rows.append(dict(day=d,term=k,mode=mode,n=len(base),gain=delta[:,0].sum(),contact=delta[:,1].sum(),
                    wins=int((delta[:,0]>1.e-14).sum()),losses=int((delta[:,0]<-1.e-14).sum())))
        print('done',d,flush=True)
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'distant_daily.csv',index=False)
    cols=['term','mode']
    r=t.drop(columns='day').groupby(cols).sum().join(t.pivot(index=cols,columns='day',values='gain'))
    r[['gain','contact']]=r[['gain','contact']].div(r.n,axis=0)*1.e6
    r.to_csv(OUT/'distant.csv')
    print(r.round(3).to_string())
if __name__=='__main__':screen()
