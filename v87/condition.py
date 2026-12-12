"""Transfer just the conditional normalized contribution of V85, keeping V81's incidence estimates."""
from v82.protect import ROOT,baseline,write,changes,np,evaluate
from v85.verify import forecasts as utility,predict,blend_scores,swap
from v86.verify import forecasts as contact
OUT=ROOT/'results_v87/conditional'
NAMES=['conditional','linear_gain','ratio']
SPEC={'primary':'conditional','anchor':'V81 two_days',
 'motivation':'V85 alone beats V6 across five dates. Replacing the 1% blend by its log expected reward hurts. Retain the original calibrated probability of action and replace just the conditional utility. Keep V67 boundary policy.',
 'controls':'Use raw predicted V85 normalized gain (no log transform), or introduce a damped offset .18*log(E[y/IDCG|action] / E[y|action]) at the end of V81. The latter estimates the cost of normalization projected onto the V85 and matched V86 outputs. Center within list and cap at 0.1. No new parameters fitted.',
 'gate':'Improve early and both late dates, D3 >=3 folds, both raw and shifted total and late vs V81. Stress before release.'}
def variants(b,a,base,v):
    z,p=baseline(b,a,base,v)
    w=z+changes(b.d.group,a)[0]['two_days']
    d=b.d
    part='test' if d.name=='test' else 'train'
    phrase=np.load(ROOT/f'results_v9/text/phrase_{part}.npy',mmap_mode='r')[d.rows]
    u,h=utility(b).astype(float).T
    _,c=contact(b).astype(float).T
    ref=swap(b,b.v12,[p.mean(0)],1)
    def apply(gain):
        m=blend_scores(d.group,d.incumbent,gain,.01)
        x=swap(b,predict(d.group,d.item,m,phrase),[p.mean(0)],1)
        return w+(x-ref)
    np.testing.assert_array_equal(apply(p[0,:,1]+3*p[0,:,2]),w)
    ratio=np.log(h)-np.log1p(2*c)
    offset=ratio-np.repeat(np.add.reduceat(ratio,b.starts)/b.sizes,b.sizes)
    return dict(v67=z,v81=w,conditional=apply((p[0,:,1]+p[0,:,2])*h),linear_gain=apply(u*h),
                ratio=w+np.clip(.18*offset,-.1,.1))
if __name__=='__main__':evaluate('v87/condition.py',SPEC,variants,OUT,NAMES)
