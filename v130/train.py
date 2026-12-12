"""Use pre-stack agreement to weight complete-slate distillation and compare a matched control."""
import argparse
from unittest.mock import patch
from v120 import train as net
from v120.train import np,ROOT,digest,load_split,group_starts
OUT=ROOT/'results_v130'
MODES=['confidence','constant']
ORIGINAL=net.teacher
SPEC={**net.SPEC,'primary':'confidence, standalone against V120 and constant. Predefined integrations are veto instead of V109, or veto only when paired with V109. Positive D1+2, D3 3+ parts, D4, late and total raw and reweighted, stress and gap before adoption.',
     'design':'Use V120 training with 4x teacher mass. For the main model reallocate mass across slates on the same training day by exp(-2 times average row variance across seven z-scored experts under the V120 teacher distribution). Normalize mean per historical day to one. The constant control uses 4x and no reallocation. No labels from predictions of the held-out search. Original V109 on D0.'}
def teacher(data,mask,mode):
    y,checks=ORIGINAL(data,mask)
    for info in checks:
        d=load_split(info['day'],labels=False)
        starts=group_starts(d.group);sizes=np.diff(np.r_[starts,len(d.rows)])
        variance=np.var(d.z[:,:7],axis=1)
        uncertainty=np.add.reduceat(y[d.rows]*variance,starts)
        confidence=np.maximum(.05,np.exp(-2.*uncertainty))
        if mode=='constant':confidence[:]=1.
        factor=4.*confidence/confidence.mean()
        y[d.rows]*=np.repeat(factor,sizes)
        np.testing.assert_allclose(np.add.reduceat(y[d.rows],starts),factor,rtol=7e-7)
        info.update(weight_percentile=np.quantile(factor,[0,.1,.5,.9,1]).tolist(),weight_mean=float(factor.mean()))
        del d
    return y,checks
def run(mode,stages):
    config={**SPEC,'mode':mode,'implementation':digest(ROOT/'v130/train.py')}
    with patch.object(net,'OUT',OUT/mode),patch.object(net,'SPEC',config),patch.object(net,'teacher',new=lambda data,mask:teacher(data,mask,mode)):
        net.run(stages)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=MODES)
    cli.add_argument('stages',nargs='+',choices=['day1','day2','late','test'])
    args=cli.parse_args()
    run(args.mode,args.stages)
