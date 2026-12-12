"""Constrain the self-supervised retrieval model to ordering items, preserving the original set."""
from v168.recover import Probe,OUT as OLD
from v164.context import ROOT,np,pd,digest,trial,against,current,PreparedNDCG
import torch
OUT=ROOT/'results_v170/inside'
NAMES=['inside','recent','middle']
SPEC=dict(primary='inside',anchor='V161 repeated',model=digest(ROOT/'v168/recover.py'),
 hypothesis='V168 gained on the five days, but lost on D0→4 due primarily to entries and exits. Keep original top-ten membership, allow new offers within it to trade positions.',
 rule='Sort only the V161 top ten by V168 affinity. Controls use V168 recent instead, or protect top three and sort positions 4 to 10 with affinity. Exact ties still resolve by ascending item ID. No retraining on the validation period.',
 gate='Positive early, D3 with 3/5 parts, D4, all, late, weighted both vs V161. The initial motivation used the gap results so the same-day and gap checks are both exploratory.')
def reorder(b,base,new,locked):
    pos=np.arange(len(base))-np.repeat(b.starts,b.sizes)
    old=np.lexsort((b.d.item,-base,b.d.group))
    rank=np.empty_like(old)
    rank[old]=pos
    flexible=(rank>=locked)&(rank<10)
    section=np.where(flexible,locked,rank)
    sort=np.lexsort((b.d.item,-new,section,b.d.group))
    assert (old[~flexible[old]]==sort[~flexible[old]]).all()
    out=np.empty(len(base))
    out[sort]=-pos
    return out
class Local(Probe):
    def __call__(self,b,a,z):
        base=current(b,a,z)[0]
        raw=super().__call__(b,a,z)
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        valid=m.ideal>0
        ref=pd.read_csv(OLD/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[m.group_ids[valid]]
        for k in ['affinity','recent']:np.testing.assert_array_equal(ref[k],m.per_query(raw[k])[valid])
        return dict(inside=reorder(b,base,raw['affinity'],0),recent=reorder(b,base,raw['recent'],0),
                    middle=reorder(b,base,raw['affinity'],3))
if __name__=='__main__':
    torch.set_num_threads(1)
    trial('v170/inside.py',SPEC,OUT,Local(),NAMES)
    against(OUT,NAMES)
    assert not pd.read_csv(OUT/'actions_vs_v161.csv')[['open_slots','contact_slots']].to_numpy().any()
