"""Test market support instead of penalizing similar pre-show peers."""
from v114.ablate import decompose,ROOT,run,np,against,pd,write
from v112.verify import actions
from v133.nest import changes,compile_kernel,CPP,digest
OUT=ROOT/'results_v135/market'
NAMES=['support','reverse','paraphrase']
SPEC=dict(primary='support',anchor='V109 veto',source=digest(CPP),
   reason='The symmetric V133 penalty lost on all 5 development and historical dates. A price confirmed by similar, independently posted offers may indicate a common market rather than item cannibalization. This idea is post-hoc and cannot be assessed on new labels.',
   rule='Use half the magnitude of the V133 symmetric penalty as a bonus, attenuated by exp(3*(batch+seconds+catalog)) to suppress synchronized or archived copies. Controls: same half-size bonus without the attenuation, or only residual similarity for titles different from the candidate.',
   gate='Early, D3 (3+ folds), D4, late, full and reweighted late and full vs V109, then stress and gap. Historical dates already used to develop the direction.')
def effects(b,a,z,p,fn):
    previous=changes(b,a,z,fn)
    base=-.5*previous['symmetric']
    scale=np.exp(3.*np.minimum(0.,p['batch']+p['seconds']+p['catalog']))
    distinct=-np.minimum(0.,previous['competing']-previous['exact'])
    return dict(support=scale*base,reverse=base,paraphrase=.5*distinct*scale)
class Trial:
    def __init__(self):self.log=[];self.fn=compile_kernel()
    def __call__(self,b,a,base,v):
        anchors,p=decompose(b,a,base,v)
        z=anchors['v109'];d=effects(b,a,z,p,self.fn)
        scores={k:z+x for k,x in d.items()}
        self.log.extend(actions(b,dict(v109=z,**scores)))
        return anchors|scores
if __name__=='__main__':
    fn=Trial()
    run('v135/market.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    pd.DataFrame(fn.log).to_csv(OUT/'actions.csv',index=False)
