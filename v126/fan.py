"""Find disjoint prior sets via two incoming links instead of a chain of consecutive slates."""
import json
from v114.ablate import decompose,ROOT,run,np,against,pd,write
from v112.verify import actions
from v118.trajectory import previous,keys,links
OUT=ROOT/'results_v126/fan'
NAMES=['double','triad','outside']
SPEC=dict(primary='double',anchor='V109 veto',hypothesis='V118 requires B to share listings with an older slate A even if A and B were different pages. Search for two different corroborated older sets visible from the current C directly, with a real minimum time separation. Require the returning item to have been absent from B.',
 rule='Take the most recent supported B as in V118. A contributes at least two other-or-own prior pointers into C, each with lag 2..1800s, total span at most 20s and minimum delay at least 20s longer than B. Require same location and prior view counts, unviewed item and no occurrence in B. Same magnitude as V118. Triad requires A also to be the prior of B. Outside considers only A that is not the prior of B.',
 gate='All development dates pooled, D3 and >=3 D3 parts, D4, all, late, weighted all and late positive vs V109 then stress and gap. Reuses all dates previously inspected.')
def features(b,a,prior=None,item=None):
    prev,ok,dt=prior if prior is not None else previous(b,a)
    row,parent,delay,count=links(b,a,prev,ok,dt)
    t=parent[row];s=row[prev]
    stable=ok&(dt>=2)&(dt<=1800)&(a[:,4]==a[prev,4])&(a[:,9]==a[prev,9])&(a[:,8]==a[prev,8])
    take=np.flatnonzero(stable&(t>=0)&(s!=t))
    ix=take[np.lexsort((s[take],row[take]))]
    result=np.zeros(len(a))
    if len(ix)>0:
        begin=np.r_[0,1+np.flatnonzero((np.diff(row[ix])!=0)|(np.diff(s[ix])!=0))]
        n=np.diff(np.r_[begin,len(ix)])
        lo=np.minimum.reduceat(dt[ix],begin);hi=np.maximum.reduceat(dt[ix],begin)
        trusted=(n>=2)&(hi-lo<=20)&(lo>=delay[row[ix[begin]]]+20.)
        rows=ix[np.repeat(trusted,n)&(a[ix,8]==0)]
        if item is None:item=keys('test' if b.d.name=='test' else 'train')[b.d.rows]
        for length in np.unique(b.sizes[t[rows]]):
            eligible=rows[b.sizes[t[rows]]==length]
            positions=b.starts[t[eligible],None]+np.arange(length)
            active=eligible[~np.any(item[eligible,None]==item[positions],axis=1)]
            c=row[active]
            result[active]=-.32*np.interp(count[c]/b.sizes[c],[.2,.5],[1.,0.])*np.interp(a[active,16],[.5,.85],[.3,1.])
    direct=(t>=0)&(parent[t]==s)
    assert np.all(result<=0)
    return dict(double=result,triad=result*direct,outside=result*(~direct))
class Trial:
    def __init__(self):self.log=[]
    def __call__(self,b,a,base,v):
        anchors,_=decompose(b,a,base,v)
        z=anchors['v109'];d=features(b,a)
        write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int((x<0).sum()),queries=int(np.logical_or.reduceat(x<0,b.starts).sum())) for k,x in d.items()})
        scores={k:z+x for k,x in d.items()}
        self.log.extend(actions(b,dict(v109=z,**scores)))
        return anchors|scores
if __name__=='__main__':
    fn=Trial()
    run('v126/fan.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    pd.DataFrame(fn.log).to_csv(OUT/'actions.csv',index=False)
