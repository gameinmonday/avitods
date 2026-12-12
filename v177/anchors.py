"""Prevent learned similarity to a previously viewed candidate from displacing that candidate itself."""
from v171.contrast import OUT as PRIOR,Visit,torch
from v164.context import ROOT,np,pd,digest,trial,against,current,PreparedNDCG,write
OUT=ROOT/'results_v177/anchors'
NAMES=['fixed','segments','first']
SPEC=dict(primary='fixed',anchor='V161 repeated',sources={p:digest(ROOT/p) for p in ('v171/contrast.py','v168/recover.py')},
 motivation='Viewed listings get no direct affinity offset, but their positions may change. Avoid competing with a viewed item purely by virtue of being similar to it.',
 rules='Sort unseen offers by V171 within the full display. Fill only slots previously assigned to unseen offers. Alternative preserves the side of every viewed item on which each unseen item appeared, or pins only the viewed items at position 1. Use lexical tie breaking.',
 gate='Early, D3 with at least 3 parts, D4, all and late, weighted all and late positive. Check direct contacts and missing history. Reused periods.')
def lock(b,a,base,proposed):
    rank=np.arange(len(base))-np.repeat(b.starts,b.sizes)
    prev=np.lexsort((b.d.item,-base,b.d.group))
    new=np.lexsort((b.d.item,-proposed,b.d.group))
    known=a[:,8]>0
    def fill(pins):
        out=prev.copy()
        out[~pins[prev]]=new[~pins[new]]
        np.testing.assert_array_equal(b.d.group[out],b.d.group[prev])
        score=np.empty_like(base)
        score[out]=-rank
        return score
    def segments():
        label=np.empty_like(prev)
        label[prev]=2*np.cumsum(known[prev])-known[prev]
        out=np.lexsort((b.d.item,-proposed,label,b.d.group))
        np.testing.assert_array_equal(out[known[prev]],prev[known[prev]])
        score=np.empty_like(base)
        score[out]=-rank
        return score
    winner=np.zeros(len(base),bool)
    winner[prev[b.starts]]=True
    return dict(fixed=fill(known),segments=segments(),first=fill(known&winner))
class Test(Visit):
    def __call__(self,b,a,z):
        base=current(b,a,z)[0]
        proposed=super().__call__(b,a,z)['specific']
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y);ok=m.ideal>0
        old=pd.read_csv(PRIOR/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
        np.testing.assert_array_equal(m.per_query(proposed)[ok],old.loc[m.group_ids[ok],'specific'])
        return lock(b,a,base,proposed)
if __name__=='__main__':
    torch.set_num_threads(1)
    trial('v177/anchors.py',SPEC,OUT,Test(),NAMES)
    against(OUT,NAMES)
