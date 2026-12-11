"""Use agreement between category-specific expert residuals and contact forecasts for one neighboring exchange."""
import json
from v72.category import experiment,ROOT,write,np,compare,baseline,residuals,OUT as CAT
OUT=ROOT/'results_v73/neighbors'
SPEC={'primary':'neighbors','observations':'V71 and V72 had positive average changes among contact queries despite weaker overall ranking. Use V72 as a vote on one near tie. There are very few contact observations; the measured effect is exploratory.',
      'interval':'Only two adjacent candidates both in the top ten, <=.09 V67 units; exclude all tied scores. Highest expected contact gain change times DCG difference wins. No future labels in the decision.',
      'votes':'A category correction large enough to cross the current gap, action probability at least .95x, contact probability at least 1.2x and at least four V3 components preferring the challenger.',
      'controls':'Relax category vote to positive sign; replay V16 thresholds on ranks 1 and 2 at the final stage with averaged tiny forecasts. D0 and D1 no V72 evidence.',
      'gate':'D2, D3 at least 3/5 and D4, total and late weighted gains over V67.'}
def exchange(b,v,p,adjust):
    order=np.lexsort((b.d.item,-v,b.d.group))
    rank=np.arange(len(order))-np.repeat(b.starts,b.sizes)
    tied=(v[order[1:]]==v[order[:-1]])&(b.d.group[order[1:]]==b.d.group[order[:-1]])
    tied=np.r_[False,tied]|np.r_[tied,False]
    ix=np.flatnonzero((rank[1:]>0)&(rank[1:]<10)&~tied[1:]&~tied[:-1])
    u=order[ix];w=order[ix+1]
    gap=v[u]-v[w]
    votes=(b.d.raw[w]>b.d.raw[u]).sum(1)
    contact=p[:,2];act=p[:,1]+contact
    focus=(gap<=.09)&(votes>=4)&(contact[w]>=1.2*contact[u])&(act[w]>=.95*act[u])
    delta=adjust[w]-adjust[u]
    n=rank[ix]+1
    priority=(contact[w]-contact[u])*(1./np.log2(n+1.)-1./np.log2(n+2.))
    def apply(mask):
        indices=np.flatnonzero(mask)
        query=b.d.group[u[indices]]
        first=np.lexsort((ix[indices],-priority[indices],query))
        chosen=indices[first[np.unique(query[first],return_index=True)[1]]]
        left=u[chosen];right=w[chosen]
        ans=v.copy();ans[left]=v[right];ans[right]=v[left]
        return ans
    strict=focus&(delta>gap)
    weaker=focus&(delta>0)
    v16=(rank[ix]==0)&(gap<=.12)&(votes>=5)&(contact[w]>1.5*contact[u])&(act[w]>=.90*act[u])
    return dict(neighbors=apply(strict),agree=apply(weaker),first=apply(v16))
def variants(b,a,base,v):
    v,p=baseline(b,a,base,v)
    change=np.zeros_like(v)
    if b.d.name not in ('0','1'):
        spec=json.loads((CAT/f'model_{b.d.name}.json').read_text())
        local=np.asarray(spec['offset'])
        c=a[:,3].astype(int)
        beta=np.asarray(spec['prior'])+local[c.clip(max=len(local)-1)]*(c<len(local))[:,None]
        change=np.clip(.30*np.einsum('ij,ij->i',residuals(b,a,v,p),beta)/.65,-.14,.14)
    ranked=exchange(b,v,p.mean(axis=0),change)
    write(OUT/f'coverage_{b.d.name}.json',{k:int((z!=v).sum()//2) for k,z in ranked.items()})
    return ranked|{'v67':v}
if __name__=='__main__':
    experiment('v73/neighbors.py',SPEC,variants,OUT)
    compare(OUT,['neighbors','agree','first'])
