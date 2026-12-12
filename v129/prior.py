"""Transfer text and price from previously viewed offers no longer on the page."""
from v114.ablate import decompose,ROOT,run,np,against,pd,write
from v112.verify import actions
from v118.trajectory import previous,keys,links
from v31.intent import OUT as WORDS
OUT=ROOT/'results_v129/prior'
NAMES=['joint','word','budget']
SPEC=dict(primary='joint',anchor='V109 veto',motivation='V40 and V81 find tastes from viewed items which are present in the current slate. Use the missing evidence from viewed alternatives in a single earlier, corroborated, same-day slate.',
    rule='Require a V118 link and positive history. A viewed item must be missing from the current slate. Match category view count, median price, location, and lag-adjusted hours since the category view to within 90 seconds. These are anonymous context proxies. A shared extra title word not already supported by V40 gives +0.10 scaled for rarity. A missing recent price uses the V81 kernel at .10 scale, only in the absence of any visible recent source. Controls use one signal at a time. Only pre-show views.',
    gate='Positive early days pooled, D3 with >=3 parts, D4, late and full, reweighted late and full relative to V109. Then stress and gap. Historical data reused.')
def prior(b,a,pointers=None,item=None,mods=None):
    raw='test' if b.d.name=='test' else 'train'
    row,parent,lag,n=links(b,a,*(pointers if pointers is not None else previous(b,a)))
    if item is None:item=keys(raw)[b.d.rows]
    if mods is None:mods=np.load(WORDS/f'{raw}_modifiers.npy',mmap_mode='r')[b.d.rows]
    seen=(a[:,8]>0)&(a[:,7]>0)&np.isfinite(a[:,10])&(a[:,9]>0)&(a[:,13]>0)&np.isfinite(a[:,12])
    word=np.zeros(len(row));budget=np.zeros_like(word)
    has=np.logical_or.reduceat(seen,b.starts)
    for j in np.flatnonzero((parent>=0)&has[parent]):
        i=parent[j];q=b.starts[j]+np.arange(b.sizes[j])
        h=b.starts[i]+np.arange(b.sizes[i])
        src=h[seen[h]&~np.isin(item[h],item[q])]
        if not len(src):continue
        src=src[np.argsort(a[src,10],kind='stable')]
        known=mods[q[seen[q]]].ravel()
        for s in src:
            assert a[s,8]>0
            match=(a[q,9]==a[s,9])&(a[q,13]==a[s,13])&(a[q,4]==a[s,4])
            match&=np.abs(3600.*(a[q,12].astype(float)-float(a[s,12]))-lag[j])<=90
            ix=q[match&(a[q,8]==0)]
            if not len(ix):continue
            rec=float(a[s,10])+lag[j]/3600.
            terms=mods[s]
            for token in terms[(terms>0)&~np.isin(terms,known)]:
                shared=ix[np.any(mods[ix]==token,axis=1)]
                rarity=np.clip(1.-2.*(len(shared)-1)/max(1,len(ix)),0.,1.)
                word[shared]=np.maximum(word[shared],.10*rarity*np.exp(-rec/168.))
            if rec>=48 or a[s,1]<=0 or a[s,9]<2 or np.any(match&seen[q]&(a[q,10]<48)):continue
            ix=ix[(budget[ix]==0)&(a[ix,1]>0)]
            x=np.log(a[ix,1].astype(float))
            mu,price=np.log(a[s,[13,1]].astype(float))
            kernel=lambda t:np.exp(-np.abs(x-t)/.55)
            budget[ix]=.10*(kernel(price)-kernel(mu))*min(1.,(a[s,9]-1)/3.)*min(1.,abs(price-mu)/.45)*np.exp(-rec/168.)
    assert np.isfinite(budget+word).all()
    return dict(joint=budget+word,word=word,budget=budget)
class Trial:
    def __init__(self):self.log=[]
    def __call__(self,b,a,base,v):
        anchors,_=decompose(b,a,base,v)
        z=anchors['v109'];d=prior(b,a)
        write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int((x!=0).sum()),queries=int(np.logical_or.reduceat(x!=0,b.starts).sum())) for k,x in d.items()})
        scores={k:z+x for k,x in d.items()}
        self.log.extend(actions(b,dict(v109=z,**scores)))
        return anchors|scores
if __name__=='__main__':
    fn=Trial()
    run('v129/prior.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    pd.DataFrame(fn.log).to_csv(OUT/'actions.csv',index=False)
