"""Test whether older recorded views still contribute beyond V109's existing revisit layer."""
from v114.ablate import decompose,ROOT,run,np,against,pd
from v112.verify import actions
OUT=ROOT/'results_v121/returning'
NAMES=['delayed','once','repeated']
SPEC=dict(primary='delayed',anchor='V109 veto',diagnostic='See v121.early. On development days 0-2 the residual ratio between 72 and 96 hours was 75.93/57.15. Other 48-144h age groups also had a ratio above one. Exploratory, many columns examined.',
   rule='Viewed listings with age of last view 48-168h. Triangular-plateau bump +.15 from 72 to 120h, zero at 48 and 168. Controls only on listings with one or multiple views, respectively.',
   gate='Positive pooled D0-2, D3 with 3 folds, D4, total, late and both weighted totals vs V109. Stress and temporal gap before adoption.')
def changes(a):
    add=.15*np.interp(np.nan_to_num(a[:,10],nan=0.),[48,72,120,168],[0,1,1,0])
    add*=a[:,8]>0
    return dict(delayed=add,once=add*(a[:,8]==1),repeated=add*(a[:,8]>1))
class Trial:
    def __init__(self):self.log=[]
    def __call__(self,b,a,base,v):
        anchors,_=decompose(b,a,base,v)
        z=anchors['v109'];scores={k:z+x for k,x in changes(a).items()}
        self.log.extend(actions(b,dict(v109=z,**scores)))
        return anchors|scores
if __name__=='__main__':
    fn=Trial()
    run('v121/returning.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    pd.DataFrame(fn.log).to_csv(OUT/'actions.csv',index=False)
