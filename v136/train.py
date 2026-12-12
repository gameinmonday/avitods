"""Distil V3 expert ordering using an explicit teacher margin, controlling for extra loss weight."""
from v130.train import ROOT,digest,net,ORIGINAL,np,patch,argparse,SPEC as PREVIOUS
OUT=ROOT/'results_v136'
MODES=['margin','strong']
SPEC={**PREVIOUS,'design':'Teacher CE weight 13.6 on an unmodified V120 soft target for strong. Margin uses the same weight to match pairwise log odds within each slate: weighted square loss for the centered difference between log expected normalized gain and teacher logits under teacher mass. Its curvature at the target matches listwise CE. All real labels, pCTR, training batches, initialization and schedule kept. V109 unchanged D0.',
 'primary':'Compare centered logit matching against a stronger CE control and V130 constant, then individually compare each veto with the full V109 gate. Require positive development D1–2, D3 including 3/5 folds, D4, pooled and late, weighted pooled and late before any release.'}
def run(mode,stages):
    from v6.tiny_train import _list_loss
    config={**SPEC,'mode':mode,'implementation':digest(ROOT/'v136/train.py')}
    def target(data,mask):
        y,checks=ORIGINAL(data,mask)
        return 16.*y,checks
    turn=[False]
    def objective(logits,y,g,n,active):
        # The real-label tensor can contain zeros. Mark the two successive calls explicitly.
        turn[0]=not turn[0]
        if turn[0] or mode=='strong':
            return _list_loss(logits,y,g,n,active)
        p=y/16.
        assert bool((p>0).all()) and active==n and abs(float(p.sum())-n)<.002
        r=logits-p.log()
        mean=torch.zeros(n,dtype=r.dtype).scatter_add_(0,g,r*p)
        return 8.*(p*(r-mean[g]).square()).sum()/n
    import torch
    with patch.object(net,'OUT',OUT/mode),patch.object(net,'SPEC',config),patch.object(net,'teacher',new=target),patch.object(net,'tiny_train_list',new=objective):
        net.run(stages)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=MODES)
    cli.add_argument('stages',nargs='+',choices=['day1','day2','late','test'])
    args=cli.parse_args()
    run(args.mode,args.stages)
