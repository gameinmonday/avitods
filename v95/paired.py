"""Estimate the effect of price grouping while canceling shared random initialization noise."""
from copy import copy
from v82.protect import ROOT,write,baseline,changes,np,evaluate,pd
from v74.hash_bag import shortlist,update_shortlist,pipeline
from v89.rebuild import data,COL
from v92.rebuild import branch
from evaluate import standardize_by_query,PreparedNDCG,paired_delta
OUT=ROOT/'results_v95/paired'
NAMES=['paired','independent','vote']
SPEC={'primary':'paired','idea':'The price model beats its own matched original in both seed sets. But the second set of seeds by itself lowers overall ensemble quality. Keep the released DeepSets score, add only paired changes in the standardized component from turning the location group into a price group. Average the two paired effects equally, apply with 50% damping.',
      'controls':'Use only the second paired contrast with the same damping, or use the two-contrast forecast as a ballot only. Remap the shortlisting scores as in V89.',
      'gate':'Early, D3 >=3 parts, D4, raw and shifted pooled and late positive vs V81. Confirm under stress.'}
def variants(b,a,base,v):
    d=b.d;z,p=baseline(b,a,base,v)
    w=z+changes(d.group,a)[0]['two_days']
    phase='test' if d.name=='test' else 'train'
    phrase=np.load(ROOT/f'results_v9/text/phrase_{phase}.npy',mmap_mode='r')[d.rows]
    price0,proxy=data(d)
    base0=d.raw[:,COL]
    base1=branch(d,'original').astype(float)
    price1=branch(d,'price').astype(float)
    keep=shortlist(d,proxy)
    old=pipeline(b,d.incumbent,p,phrase)
    result=dict(v67=z,v81=w)
    def update(s):
        changed=copy(b);cn=changed.d=copy(d);cn.z=d.z.copy();cn.raw=d.raw.copy()
        cn.raw[:,COL]=s
        cn.z[:,COL]=standardize_by_query(d.group,s)
        anchor,_=cn.reconstruct()
        hard=update_shortlist(d,anchor,keep)
        cn.raw[:,-1]=hard
        cn.z[:,-1]=standardize_by_query(d.group,hard)
        _,v3=cn.reconstruct()
        now=pipeline(changed,v3,p,phrase)
        return w+(now-old)
    delta0=price0.astype(float)-base0
    delta1=price1-base1
    both=base0+.25*(delta0+delta1)
    ballot=copy(b);ballot.d=copy(d);ballot.d.raw=d.raw.copy();ballot.d.raw[:,COL]=both
    result.update(paired=update(both),independent=update(base0+.5*delta1),
                  vote=w+(pipeline(ballot,d.incumbent,p,phrase)-old))
    return result
if __name__=='__main__':evaluate('v95/paired.py',SPEC,variants,OUT,NAMES)
