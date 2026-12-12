"""A calibrated competitor-price adjustment can be too strong after a recent markdown."""
from v155.refresh import ROOT,OUT as PREV,HISTORY,np,write,trial,digest,current,against
OUT=ROOT/'results_v156/reprice'
NAMES=['reduce','edit','price']
SPEC=dict(primary='reduce',anchor='V150 both',history=HISTORY,source=digest(ROOT/'v155/refresh.py'),
    hypothesis='Basing a bonus on a price cut alone underperformed on all covered dates in V155. The model already sees the lower price. It may overstate the advantage of a stale or edited offer.',
    rule='For an unchanged title with a lower price apply half the original V155 bonus as a penalty. When the title also changed, retain V155 simultaneous. Controls: penalty on unchanged title only, penalty on price changes in either direction without the title guard. This is post hoc after a sign check and needs stress and gap evidence.',
    gate='Positive early, D3 with at least three parts, D4, late and all, reweighted all and late vs V150. Check contacts and gap.')
def changes(a,v):
    edit=(v&2)>0;price=(v&4)>0;lower=(v&16)>0
    delta=-.16*(edit&price)*np.where(a[:,8]>0,.5,1.)
    cut=-.05*(lower&~edit)
    return dict(reduce=delta+cut,edit=cut,price=-.05*price)
def scoring(b,a,z):
    base=current(b,a,z)[0]
    v=np.load(PREV/'train.npy',mmap_mode='r')[b.d.rows]
    return {k:base+d for k,d in changes(a,v).items()}
if __name__=='__main__':
    trial('v156/reprice.py',SPEC,OUT,scoring,NAMES)
    against(OUT,NAMES)
