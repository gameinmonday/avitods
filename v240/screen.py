"""Only early dates are used to choose how far to move a listing."""
from v240.early import ROOT,np,pd,PreparedNDCG,dataset,current
from v240.features import read,fields
from v200.evaluate import compact,observe
OUT=ROOT/'results_v240/early'
def directions(b,a,x):
    v=fields(b,a,x)
    ok=v['enough']&v['unseen']
    low=v['value_pct']<=.25
    high=v['value_pct']>=.75
    strong=v['center_pct']>=.75
    quartiles=low.astype(float)-high
    deep=v['diff']< -1.
    basic=dict(price=(1.-2.*v['value_pct']),quartiles=quartiles,
         demand=quartiles*strong,discount=deep,bargain=strong&low,rich=-(strong&high).astype(float),
         early_deal=v['tight']&low&(v['age_pct']>=.75))
    return {k:x*ok for k,x in basic.items()}
def zones(b,s):
    rank=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    original=np.lexsort((b.d.item,-s,b.d.group))
    def scope(x,t):
        if t=='free':return s+x
        first=dict(ten=0,inner=1,tail=3)[t]
        allowed=(rank>=first)&(rank<10)
        keep=original[allowed]
        new=original.copy()
        changed=np.lexsort((b.d.item[keep],-(s[keep]+x[keep]),b.d.group[keep]))
        new[allowed]=keep[changed]
        out=np.empty(len(s),float)
        out[new]=-rank
        return out
    return scope
def measure(day,generate,widths=(.10,),where=('free','ten','inner','tail')):
    assert day in (0,1,2)
    b,a,z=dataset(day)
    s=current(b,a,z)
    metric=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=metric.ideal>0
    subset,ix=compact(b,ok)
    part=PreparedNDCG(subset.d.group,subset.d.item,b.d.y[ix])
    valid=part.ideal>0
    assert valid.all()
    base=observe(subset,part,valid,s[ix])
    apply=zones(subset,s[ix])
    rows=[]
    for name,effect in generate(day,b,a,s).items():
        assert effect.shape==s.shape and np.isfinite(effect).all()
        d=effect[ix]
        for width in widths:
            for t in where:
                pred=apply(width*d,t)
                result=observe(subset,part,valid,pred)
                diff=result-base
                if t!='free':assert not diff[:,2:].any()
                delta=diff[:,0]
                rows.append(dict(day=day,name=name,width=width,area=t,queries=len(delta),gain=delta.sum(),var=delta@delta,contacts=diff[:,1].sum(),
                    open_slots=diff[:,2].sum(),contact_slots=diff[:,3].sum(),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    print('checked',day,len(rows),flush=True)
    return rows
def benchmark(out,generate,widths=(.10,),where=('free','ten','inner','tail')):
    out.mkdir(exist_ok=True,parents=True)
    rows=[row for i in range(3) for row in measure(i,generate,widths,where)]
    t=pd.DataFrame(rows)
    t.to_csv(out/'screen.csv',index=False)
    keys=['name','width','area']
    g=t.drop(columns='day').groupby(keys).sum()
    g['delta']=g.gain/g.queries
    g['contact']=g.contacts/g.queries
    g['se']=np.sqrt(g['var'])/g.queries
    g['z']=g.delta/g.se
    g=g.join(t.assign(delta=t.gain/t.queries).pivot(index=keys,columns='day',values='delta'))
    g['positive']=(g[[0,1,2]]>0).sum(axis=1)
    g.to_csv(out/'screen_summary.csv')
    key=['delta','se','contact',0,1,2]
    h=g.copy()
    h[key]*=1e6
    print(h.sort_values('z',ascending=False)[key+['z','contact_slots','wins','losses']].round(2).head(30).to_string())
if __name__=='__main__':benchmark(OUT,lambda day,b,a,s:directions(b,a,read(str(day))))
