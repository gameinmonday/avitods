"""Visibility of a skipped offer when it first occurred, relative to competing offers at the time."""
from v114.ablate import decompose,ROOT,run,np,against,pd,write
from v112.verify import actions
from v118.skip import adjustment,previous
OUT=ROOT/'results_v131/visibility'
NAMES=['prior','both','stable']
SPEC=dict(primary='prior',anchor='V109 veto',hypothesis='V118 relies on present pCTR percentile for salience. For a skipped item, the chance that it was noticed earlier also depends on where it stood against other candidates in A. Its current relevance may have changed following a reformulation. No ranks inferred from clicks.',
    rule='Swap out V118 present salience for salience in A, with the same .30 at or below 50th to 1.00 at or above 85th. Controls use product of both saliences or fade out the original effect when relative pCTR rank improves by 10 to 40 percentile points.',
    gate='Early, D3 with >=3 folds, D4, late, overall and reweighted late and overall gains vs V109. Check direct contact, temporal gap and stress before adoption. Reused dates.')
def changes(b,a,pointers=None,item=None):
    prior=pointers if pointers is not None else previous(b,a)
    prev,ok,dt=prior
    base=adjustment(b,a,prior=prior,item=item)
    ix=np.flatnonzero(base)
    assert ok[ix].all() and (dt[ix]>0).all()
    before=a[prev[ix],16].astype(float)
    now=a[ix,16].astype(float)
    salience=lambda t:np.interp(t,[.5,.85],[.30,1.])
    old=salience(before)
    alt=base.copy();alt[ix]=base[ix]*old/salience(now)
    joint=base.copy();joint[ix]*=old
    stable=base.copy();stable[ix]*=np.interp(now-before,[.1,.4],[1.,0.])
    return dict(intermittent=base,prior=alt,both=joint,stable=stable)
class Trial:
    def __init__(self):self.log=[]
    def __call__(self,b,a,base,v):
        anchors,_=decompose(b,a,base,v)
        z=anchors['v109'];d=changes(b,a)
        write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int((x!=0).sum()),queries=int(np.logical_or.reduceat(x!=0,b.starts).sum())) for k,x in d.items()})
        scores={k:z+x for k,x in d.items()}
        self.log.extend(actions(b,dict(v109=z,**scores)))
        return anchors|scores
if __name__=='__main__':
    fn=Trial()
    run('v131/visibility.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    tab=pd.DataFrame(fn.log);tab.to_csv(OUT/'actions.csv',index=False)
    f=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    old=pd.read_csv(ROOT/'results_v118/chain/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(old.loc[f.query_index,'intermittent'],f.intermittent)
