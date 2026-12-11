"""Sensitivity of the fixed affordable version to archive depth. No alternative score is selected here."""
import numpy as np
from evaluate import PreparedNDCG,paired_delta
from v47.posterior import Boundary,frozen,ROOT,write
from v58.reach import data,Counts
from v59.rediscovery import signal,OUT
def refresh(h,t,days):
    ix=np.flatnonzero(np.isin(h[2],days))
    k,idx=np.unique(h[1][ix],return_index=True)
    count=Counts(h[0][ix[idx]]).get(t[0])
    local=k[np.searchsorted(k,t[1]).clip(max=len(k)-1)]==t[1]
    return count-local,local
def correction(b,a,exposure):
    out,local=exposure
    return (.085*np.interp(a[:,23],[0,.2,.5,.75,1],[1.42,1.38,1.,.38,.4]))*(((out+local)>0)*(a[:,8]==0)/np.sqrt(1.+np.maximum(0.,out.astype(float)-3.)))
def main():
    h=data('train')
    aggregate={}
    for day in [3,4]:
        b=Boundary(day,labels=True)
        a,base,v40,v=frozen(b)
        t=[x[b.d.rows] for x in h]
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        valid=m.ideal>0
        baseline=m.per_query(v)[valid]
        exact=signal(b,a)['affordable']
        results={}
        for dates in [[0,1,2],[0,1],[0,2],[1,2],[0],[1],[2]]:
            change=correction(b,a,refresh(h,t,dates))
            if dates==[0,1,2]:np.testing.assert_array_equal(exact,change)
            after=m.per_query(v+change)[valid]
            label=','.join(map(str,dates))
            results[label]=dict(**paired_delta(after,baseline),changed=int(np.count_nonzero(abs(after-baseline)>1e-14)),active=int(np.count_nonzero(change)))
            print(day,label,results[label]['changed'],round(results[label]['mean'],8),flush=True)
            aggregate.setdefault(label,[]).append(after-baseline)
        write(OUT/f'archive_d{day}.json',results)
        del b,a,t
    late={}
    for k,arrays in aggregate.items():
        x=np.concatenate(arrays)
        late[k]=paired_delta(x,np.zeros_like(x))
        print('both',k,round(late[k]['mean'],8),flush=True)
    write(OUT/'archive_late.json',late)
if __name__=='__main__':main()
