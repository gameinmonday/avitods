"""Increase a correction only where different sources agree on direction."""
from v114.ablate import decompose,ROOT,run,np,against,pd,write
from v112.verify import actions
OUT=ROOT/'results_v117/support'
NAMES=['independent','pair_only','interests']
SPEC=dict(primary='independent',anchor='V109 veto',hypothesis='Global V116 slopes did not transfer to both late dates. A correction confirmed by different signal families may be more robust.',
 rule='Group supply evidence, current user history, within-day repeats, matching, and learned pairs. Center each family at the within-search average. Among the two strongest magnitudes of the same sign raise the weaker magnitude by 40 percent, capped at 0.08. Subtract negative votes. Controls only accept support between learned pairs and the non-learned sum, or only from the user, supply and repeat families.',
 gate='Early, D3 with 3+ folds, D4, total and late positive, shifted total and late positive vs V109. Then added shift checks. Reused validation dates.')
def adjust(b,p):
    def rel(x):return x-np.repeat(np.add.reduceat(x,b.starts)/b.sizes,b.sizes)
    supply=rel(p['batch']+p['seconds']+p['catalog']+p['rediscovery'])
    interests=rel(p['revisit']+p['fresh']+p['budget']+p['related'])
    fatigue=rel(p['repeated'])
    text=rel(p['phrase']+p['rewrite'])
    pairs=rel(p['pairs'])
    def second(*parts):
        x=np.stack(parts)
        return np.minimum(np.partition(x,-2,axis=0)[-2].clip(0),.2)
    def vote(*parts):return .4*(second(*parts)-second(*[-x for x in parts]))
    return dict(independent=vote(supply,interests,fatigue,text,pairs),pair_only=vote(pairs,supply+interests+fatigue+text),interests=vote(supply,interests,fatigue))
class Trial:
    def __init__(self):self.log=[]
    def __call__(self,b,a,base,v):
        anchors,parts=decompose(b,a,base,v)
        z=anchors['v109'];res={k:z+d for k,d in adjust(b,parts).items()}
        self.log.extend(actions(b,dict(v109=z,**res)))
        return anchors|res
if __name__=='__main__':
    fn=Trial()
    run('v117/support.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    pd.DataFrame(fn.log).to_csv(OUT/'actions.csv',index=False)
