"""Train learned leave-one-out comparisons against a uniform pooling control."""
import argparse
from unittest.mock import patch
from v130.train import net,teacher,ROOT,digest,SPEC as V130
from v132.model import expanded
OUT=ROOT/'results_v132'
MODES=['adaptive','uniform']
SPEC={**V130,'design':'V130 constant with four learned weighted pools of the other listings. In each pool compare four values per candidate to a normalized weighted average of the four values of its peers. The new logit residual is an MLP on those values, signed differences and absolute differences. Uniform control fixes all four sets of weights at one, otherwise same initial weights and architecture. For D0 retain the original V109 predictions.',
     'primary':'Adaptive standalone vs uniform, V130 constant and V109. Check veto/adaptive + agreement with V109 and uniform in V109. Require positive D1+2, D3 with 3 folds and D4, all/late plain and weighted. Stress and temporal gap before promotion.'}
def run(mode,stages):
    config={**SPEC,'mode':mode,'model':digest(ROOT/'v132/model.py'),'implementation':digest(ROOT/'v132/train.py'),'loss':digest(ROOT/'v130/train.py')}
    with patch.object(net,'OUT',OUT/mode),patch.object(net,'SPEC',config),patch.object(net,'teacher',new=lambda data,mask:teacher(data,mask,'constant')),patch.object(net,'expanded',new=lambda n:expanded(n,mode=='adaptive')):
        net.run(stages)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=MODES)
    cli.add_argument('stages',nargs='+',choices=['day1','day2','late','test'])
    args=cli.parse_args()
    run(args.mode,args.stages)
