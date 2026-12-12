"""Early held-out gradients for V248 by local peer quality."""
from v240.early import diagnostic,aggregate
from v250.base import score,dataset,ROOT,np,pd
from v255.features import observations,diagnostics
OUT=ROOT/'results_v255/early'

def one(day):
    assert day in (0,1,2)
    b,a,_=dataset(day)
    s=score(b)
    ix,describe=diagnostic(b,s)
    values=observations(str(day),b,a)
    v={k:x[ix] for k,x in values.items()}
    rows=[]
    for group,kind,mask,vals in diagnostics(v):
        for name,value in vals.items():
            rows.append(dict(day=day,group=group,kind=kind,key=name,**describe(mask,value)))
    print('done',day,flush=True)
    return rows

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame([row for day in range(3) for row in one(day)])
    t.to_csv(OUT/'daily.csv',index=False)
    summary=aggregate(t)
    summary.to_csv(OUT/'summary.csv')
    z=summary.query('nonzero>=1000').copy()
    z['agree']=np.where(z.z*z.local_z>0,np.sqrt(abs(z.z*z.local_z)),0)
    print(z.sort_values('agree',ascending=False).head(17)[['nonzero','gain','contact','z','local_z','gain_0','gain_1','gain_2','near_0','near_1','near_2']].round(3).to_string())
