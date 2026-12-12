"""D0–2 only. Distinguish overlapping motifs and top-ten entry effects."""
from v219.early import graph,diag,has,check,pd,np,OUT,dataset,current
from v219.rules import terms,shifts
from v210.against import rerank,observe,PreparedNDCG
def one(d):
    assert d<=2
    b,a,z=dataset(d)
    s=current(b,a,z)
    ix,effect=diag(b,a,s)
    unseen=a[:,8]==0
    x=graph(b)
    t=terms(x)
    code=4*t['chain']+2*t['burst']+t['fan']
    detail=[]
    for val in range(1,8):
        mask=(code==val)&unseen
        detail.append(dict(day=d,burst=bool(val&2),fan=bool(val&1),chain=bool(val&4),**effect(mask[ix])))
    rows=[]
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    base=observe(b,m,ok,s)
    for k,v in shifts(x,unseen).items():
        for mode,score in [('locked',rerank(b,s,v)),('open',s+v)]:
            delta=observe(b,m,ok,score)-base
            rows.append(dict(day=d,model=k,mode=mode,n=len(base),gain=delta[:,0].sum(),contact=delta[:,1].sum(),
                             wins=int((delta[:,0]>1.e-14).sum()),losses=int((delta[:,0]<-1.e-14).sum()),
                             open_slots=int(delta[:,2].sum()),contact_slots=int(delta[:,3].sum())))
    print('done',d,flush=True)
    return rows,detail
if __name__=='__main__':
    check();t=[];m=[]
    for d in range(3):
        a,b=one(d)
        t.extend(a);m.extend(b)
    frame=pd.DataFrame(t)
    frame.to_csv(OUT/'screen_daily.csv',index=False)
    cols=['model','mode']
    r=frame.drop(columns='day').groupby(cols).sum().join(frame.pivot(index=cols,columns='day',values='gain'))
    r[['gain','contact']]=r[['gain','contact']].div(r.n,axis=0)*1.e6
    r.to_csv(OUT/'screen.csv')
    print(r.round(3).to_string())
    sets=pd.DataFrame(m)
    cols=['burst','fan','chain']
    sets.to_csv(OUT/'overlaps_daily.csv',index=False)
    r=sets.drop(columns='day').groupby(cols).sum().join(sets.pivot(index=cols,columns='day',values='delta'))
    r.to_csv(OUT/'overlaps.csv')
    print(r.round(3).to_string())
