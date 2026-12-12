"""Apply the V178 membership check to the mean contrasts of V172."""
from v172.seeds import Sweep,NAMES,OUT as BEFORE
from v180.context import trial,write,digest,ROOT,np,pd,torch,edge,heads,against,verify
from v164.context import current as prior
OUT=ROOT/'results_v182/pool'
SPEC=dict(primary='average',anchor='V178 veto',
    sources={f:digest(ROOT/f) for f in ['v172/seeds.py','v178/edge.py','v180/context.py']},
    hypothesis='Averaging retrieval contrasts can reduce initialization sensitivity of proposed moves. Review replacements after aggregation with the V178 veto. Original three V172 branches without additional tuning.',
    gate='Require improvement on both early and late sets, D3 (at least 3/5 parts), D4, all, weighted all/late vs V178. Gap and missing history before adoption.')
class Check(Sweep):
    def __call__(self,b,a,z):
        proposals=super().__call__(b,a,z)
        p=heads(b)
        base=prior(b,a,z)[0]
        scores={}
        for k,s in proposals.items():
            verify(b,s,BEFORE,k)
            scores[k]=edge(b,a,base,s,p)['veto']
        return scores
if __name__=='__main__':
    torch.set_num_threads(1)
    trial('v182/pool.py',SPEC,OUT,Check(),NAMES)
    against(OUT,NAMES)
