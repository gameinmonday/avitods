"""Rebuild the stack with V90 utility pooling and the original hard16 candidates."""
from copy import copy
from v82.protect import ROOT,write,baseline,changes,np,evaluate
from v74.hash_bag import proxy_source,shortlist,update_shortlist,pipeline,COMPONENTS
from evaluate import standardize_by_query,PreparedNDCG
from v90.trainer import SPEC as PRE,OUT,WINDOWS
NAMES=['peer','replace','ballot']
SPEC=dict(PRE,controls=NAMES[1:])
COL=COMPONENTS.index('deepsets')
def data(d):
    def read(stage,phase,raw):
        folder=ROOT/WINDOWS[stage]
        part='train' if phase in ['3','4'] else 'test'
        pred=np.load(OUT/stage/'pred.npy',mmap_mode='r')
        if part=='train':
            rows=np.flatnonzero(np.load(ROOT/'cache/day_train.npy',mmap_mode='r')>=3)
            idx=np.searchsorted(rows,raw)
            np.testing.assert_array_equal(raw,rows[idx])
            return pred[idx],proxy_source(folder,part,raw)
        return pred,proxy_source(folder,part,np.arange(len(pred)))
    if d.name=='0':
        p=np.empty(len(d.rows),np.float32);proxy=np.empty(len(d.rows),np.float32)
        for half in (0,1):
            ix=np.flatnonzero(d.fold==half)
            stage='half'+str(half)
            np.testing.assert_array_equal(d.rows[ix],np.load(ROOT/WINDOWS[stage]/'split/test_rows.npy'))
            p[ix],proxy[ix]=read(stage,d.name,d.rows[ix])
        return p,proxy
    stage={'1':'day1','2':'day2','3':'late','4':'late','test':'test'}[d.name]
    return read(stage,d.name,d.rows)
def variants(b,a,base,v):
    d=b.d
    z,p=baseline(b,a,base,v)
    w=z+changes(d.group,a)[0]['two_days']
    phase='test' if d.name=='test' else 'train'
    phrase=np.load(ROOT/f'results_v9/text/phrase_{phase}.npy',mmap_mode='r')[d.rows]
    new,proxy=data(d)
    keep=shortlist(d,proxy)
    old=pipeline(b,d.incumbent,p,phrase)
    result=dict(v67=z,v81=w,original_net=d.raw[:,COL],price_net=new)
    for weight in [0.,.5,1.]:
        changed=copy(b);cn=changed.d=copy(d);cn.z=d.z.copy();cn.raw=d.raw.copy()
        s=d.raw[:,COL]+weight*(new.astype(float)-d.raw[:,COL])
        cn.raw[:,COL]=s
        if weight==.5:result['ballot']=w+(pipeline(changed,d.incumbent,p,phrase)-old)
        cn.z[:,COL]=standardize_by_query(d.group,s)
        anchor,_=cn.reconstruct()
        hard=update_shortlist(d,anchor,keep)
        cn.raw[:,-1]=hard
        cn.z[:,-1]=standardize_by_query(d.group,hard)
        _,v3=cn.reconstruct()
        now=pipeline(changed,v3,p,phrase)
        if not weight:
            np.testing.assert_array_equal(v3,d.incumbent)
            np.testing.assert_array_equal(now,old)
        else:result['peer' if weight<1 else 'replace']=w+(now-old)
    return result
if __name__=='__main__':evaluate('v90/rebuild.py',SPEC,variants,OUT,NAMES+['original_net','price_net'])
