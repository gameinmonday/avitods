"""Fit local softmax rankers with V109 offsets around the two largest discount jumps."""
from unittest.mock import patch
import json
from v125 import boost
from v125.boost import ROOT,np,run,against,write,decompose,features,PreparedNDCG,pd,History
from v112.verify import actions
OUT=ROOT/'results_v128/windows'
NAMES=['two_windows','head','shortlist']
SPEC=dict(primary='two_windows',anchor='V109 veto',schedule=boost.SPEC['schedule'],settings=boost.SPEC,
    rule='V125 context used all candidates, possibly fitting easy tail positions. Train its loss over two disjoint windows of the frozen V109 order, positions 1–5 and 6–15. These cover the largest jumps in NDCG@10 discount at ranks 1 and 10. Use a shared function in both. Controls use just positions 1–5, or a single 1–15 window. All target/IDCG gains use the full original IDCG. Only training windows with nonzero gain matter. Predict as V125 on the entire slate.',
    gate='D0 and D1 unchanged, D2, D3 with 3+ folds, D4, late, full and both weighted positive. Require direct contribution audit, stress and temporal gap. Dates repeatedly evaluated.')
def window(b,x,z,mode):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    order=np.lexsort((b.d.item,-z,b.d.group))
    rank=np.arange(len(z))-np.repeat(b.starts,b.sizes)
    limit=5 if mode=='head' else 15
    valid=(rank<limit)&np.repeat(m.ideal>0,b.sizes)
    local=order[valid]
    bucket=b.d.group[local].astype(np.int64)*2+(rank[valid]>=5 if mode=='two_windows' else 0)
    starts=np.r_[0,1+np.flatnonzero(bucket[1:]!=bucket[:-1])]
    sizes=np.diff(np.r_[starts,len(local)])
    target=b.d.y[local].astype(float)/np.repeat(m.ideal,b.sizes)[valid]
    good=(np.add.reduceat(target,starts)>0)&(sizes>1)
    keep=np.repeat(good,sizes)
    rows=local[keep]
    # V125 checks that the original search IDs do not appear in the evaluation day.
    ids=np.unique(b.d.group[rows])
    assert np.isfinite(target).all() and np.all(target<=1.) and sizes[good].sum()==len(rows)
    return History(x[rows],z[rows],target[keep],sizes[good],ids)
class Trial:
    def __init__(self):self.history=[];self.log=[]
    def __call__(self,b,a,base,v):
        anchors,parts=decompose(b,a,base,v)
        z=anchors['v109']
        x,columns,ends=features(b,a,parts,z)
        ix=ends['context'];x=x[:,:ix]
        day=int(b.d.name);dates=SPEC['schedule'][b.d.name]
        out={};info={}
        for k in NAMES:
            if dates:
                with patch.object(boost,'OUT',OUT):
                    delta,p=boost.fit(day,k,[self.history[i][k] for i in dates],columns[:ix],x,b)
                p['windows']=p.pop('queries')
                p['queries']=sum(len(self.history[i][k].ids) for i in dates)
                info[k]=p
                out[k]=z+delta
            else:out[k]=z
        if day<3:self.history.append({k:window(b,x,z,k) for k in NAMES})
        write(OUT/f'day{day}.json',dict(dates=dates,fits=info))
        self.log.extend(actions(b,dict(v109=z,**out)))
        return anchors|out
if __name__=='__main__':
    fn=Trial()
    run('v128/windows.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    pd.DataFrame(fn.log).to_csv(OUT/'actions.csv',index=False)
