"""Are the extremes of within-search price undervalued by V109?"""
from v114.ablate import decompose,ROOT,run,np,against,pd
from v112.verify import actions
OUT=ROOT/'results_v124/tails'
NAMES=['both','bargain','premium']
SPEC=dict(primary='both',anchor='V109 veto',diagnostic='Days 0–2, v121.early. The bottom price decile had +6.8% more mass than expected, and the top percentile +11.9%. This last group typically includes the most expensive item. Many other groupings explored.',
    rule='Monotone ramp for each tail from percentile 0.2 and 0.8 to +0.08 at 0 and 1 respectively, attenuate nominal prices <=10 and slates with a single price. Use the existing average-rank percentile, without re-fitting. Controls separate each tail.',
    gate='Positive pooled D0-2, D3 with 3 folds, D4, total, late and both weighted totals vs V109. Stress and temporal gap before adoption.')
def changes(a):
    rank=a[:,23].astype(float)
    c=.08*(a[:,1]>10)*(a[:,41]<1.)
    lo=c*np.clip(1.-rank/.2,0,1)
    hi=c*np.clip((rank-.8)/.2,0,1)
    return dict(both=lo+hi,bargain=lo,premium=hi)
class Trial:
    def __init__(self):self.log=[]
    def __call__(self,b,a,base,v):
        anchors,_=decompose(b,a,base,v)
        z=anchors['v109'];scores={k:z+x for k,x in changes(a).items()}
        self.log.extend(actions(b,dict(v109=z,**scores)))
        return anchors|scores
if __name__=='__main__':
    fn=Trial()
    run('v124/tails.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    pd.DataFrame(fn.log).to_csv(OUT/'actions.csv',index=False)
