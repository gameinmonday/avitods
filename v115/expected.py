"""Test alternative vetoes for the V112 conditional action predictor, leaving its training unchanged."""
from v105.history import ROOT,anchor,np,pd,run
from v111.contacts import against
from v112.verify import heads,swap,forecasts,V109,read,actions
OUT=ROOT/'results_v115/expected'
NAMES=['expected','both','contact','mean']
SPEC=dict(primary='expected',anchor='V109 veto',
  hypothesis='On reused OOF dates V112 scored higher as p*(1+2c) than with the fitted conditional ideal divisor. See whether this carries over to a cutoff comparator, and whether the contribution from a contact alone is useful.',
  rule='As in V109 veto, use expected gain on the same two rows. Alternatives veto only when both raw and normalized disagree, use estimated contact gain alone, or compare the arithmetic mean of V109 normalized gain and V112 raw gain.',
  gate='Require early, D3 3/5 folds, D4, both shifted and pooled all and late positive. Check direct contributions, stress, and temporal shift prior to any release.')
class Trial:
    def __init__(self):self.parts=[]
    def __call__(self,b,a,base,v):
        z,w,w102=anchor(b,a,base,v)
        ref=swap(b,b.v12,[heads(b).mean(0)],1)
        delta=b.v12-ref
        old=forecasts(b,V109).astype(float).prod(1)
        f=read(b)
        prefer=lambda x:np.add.reduceat(x*(-np.sign(delta)),b.starts)>0
        transform=lambda order:w102+np.repeat(~order,b.sizes)*delta
        out=dict(v109=transform(prefer(old)),expected=transform(prefer(f['expected'])),
                 both=transform(prefer(old)|prefer(f['expected'])),contact=transform(prefer(f['contact_gain'])),
                 mean=transform(prefer(old+f['expected'])))
        self.parts.extend(actions(b,out))
        return dict(v67=z,v81=w,v102=w102,**out)
if __name__=='__main__':
    fn=Trial()
    run('v115/expected.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    tab=pd.DataFrame(fn.parts)
    tab.to_csv(OUT/'actions.csv',index=False)
    print(tab.drop(columns='day').groupby('name').sum().to_string())
