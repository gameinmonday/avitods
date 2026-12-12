"""Evaluate the matched conditional contact model as a boundary vote and a blend component."""
from v82.protect import ROOT,baseline,write,changes,np,evaluate
from v86.train import SPEC as plan,OUT
from v67.vote import swap
from v12.text_margin import predict
from evaluate import PreparedNDCG,blend_scores
NAMES=['veto','utility','blend']
SPEC=dict(plan,choices=NAMES)
def forecasts(b):
    name=b.d.name
    def load(k):return np.load(OUT/f'{k}.npy',mmap_mode='r')
    d=b.d
    if name=='0':
        arr=np.empty((len(d.rows),2),np.float32)
        for i in [0,1]:
            idx=np.flatnonzero(d.fold==i)
            np.testing.assert_array_equal(d.rows[idx],np.load(ROOT/f'results_all_days/work/day0_fold{i}/split/test_rows.npy'))
            arr[idx]=load(f'half{i}')
    elif name in ('3','4'):
        days=np.load(ROOT/'cache/day_train.npy',mmap_mode='r')
        rows=np.flatnonzero(days>=3)
        idx=np.searchsorted(rows,d.rows)
        np.testing.assert_array_equal(rows[idx],d.rows)
        arr=load('late')[idx]
    else:arr=load('test' if name=='test' else 'day'+name)
    assert arr.shape==(len(d.rows),2) and np.isfinite(arr).all()
    return arr
def variants(b,a,base,v):
    z,p=baseline(b,a,base,v)
    w=z+changes(b.d.group,a)[0]['two_days']
    ph=forecasts(b).astype(float)
    gain=ph[:,0]*(1+2*ph[:,1])
    # Represent the scalar as two identical monotone comparator votes.
    # This array is used strictly to check gain_i > gain_j in v67.vote.swap.
    scalar=np.column_stack((1.-gain/3.,gain/6.,gain/6.))
    heads=[p.mean(0)]
    ref=swap(b,b.v12,heads,1)
    oldchange=ref!=b.v12
    approved=np.logical_or.reduceat((ref>b.v12)&oldchange,b.starts)
    extra=np.add.reduceat((gain*np.sign(ref-b.v12)),b.starts)
    cancel=np.repeat(approved&(extra<=0),b.sizes)
    veto=np.where(cancel,b.v12,ref)
    proposal=swap(b,b.v12,[scalar],1)
    part='test' if b.d.name=='test' else 'train'
    phrase=np.load(ROOT/f'results_v9/text/phrase_{part}.npy',mmap_mode='r')[b.d.rows]
    mix=blend_scores(b.d.group,b.d.incumbent,np.log(gain),.01)
    new=swap(b,predict(b.d.group,b.d.item,mix,phrase),heads,1)
    if b.d.y is not None:
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        write(OUT/f'metrics_{b.d.name}.json',dict(original_tiny=m.mean(p[0,:,1]+3*p[0,:,2]),
            contact_model=m.mean(gain),only_action=m.mean(ph[:,0]),swaps=int(approved.sum()),vetoes=int((approved&(extra<=0)).sum())))
    return dict(v67=z,v81=w,veto=w+(veto-ref),utility=w+(proposal-ref),blend=w+(new-ref))
if __name__=='__main__':evaluate('v86/verify.py',SPEC,variants,OUT,NAMES)
