"""Empirical Bayes correction for extra title terms using mature, held-out normalized gains."""
import pandas as pd
from v72.category import baseline,experiment,ROOT,write,np,compare,chronology
from v31.intent import OUT as WORDS
from v47.posterior import history
OUT=ROOT/'results_v75/modifiers'
SPEC={'primary':'modifiers','schedule':chronology['history'],
 'idea':'A token beyond the query words may identify a version, service or accessory. For each such term contrast mature prior gain/IDCG to expected mass from out-of-sample V67, calibrating temperature on the prior day. Shrink signed effects by expected mass and require at least five observations. Never use the row or its date as training evidence.',
 'pools':['global extra term','within category','within identical search text'],
 'controls':'Global evidence only and query-specific evidence only. Clip to 0.12. D2,D3,D4 positive with 3+ D3 folds and positive late/pooled shifted means to qualify.',
 'encoding':'Train split only audit uses V31 equality identifiers (no fit or vocabulary frequency filtering). A test deployment would require one train-test vocabulary.'}
def tokens(b,a):
    d=b.d
    mods=np.load(WORDS/'train_modifiers.npy',mmap_mode='r')[d.rows]
    q=np.load(ROOT/'nn_cache/train_query.npy',mmap_mode='r')[d.rows]
    return mods,q,a[:,3].astype(int)
def aggregates(b,a,v,m,q,c):
    ix,y,e=history(b,a,v,np.arange(len(v)))
    i,j=np.nonzero(m[ix])
    row=ix[i]
    return pd.DataFrame(dict(t=m[row,j],q=q[row],c=c[row],y=y[i],e=e[i]))
def estimate(hist,mods,q,c):
    i,j=np.nonzero(mods)
    tok=mods[i,j].astype('uint64')
    code=[tok,tok+(c[i].astype('uint64')<<32),tok+(q[i].astype('uint64')<<32)]
    data=pd.concat(hist,ignore_index=True)
    past=data.t.to_numpy(dtype='uint64')
    y=data.y.to_numpy();e=data.e.to_numpy()
    outputs=[]
    for k,query in enumerate(code):
        source=past if k==0 else past+(data[['t','c','q'][k]].to_numpy(dtype='uint64')<<32)
        index,inv,n=np.unique(source,return_inverse=True,return_counts=True)
        gain=np.bincount(inv,weights=y);expected=np.bincount(inv,weights=e)
        lookup=np.searchsorted(index,query).clip(max=len(index)-1)
        prior=[14.,9.,5.][k]
        score=(gain-expected)/(prior+expected)
        ready=(index[lookup]==query)&(n[lookup]>=5)
        effect=score[lookup]*ready
        agg=np.bincount(i,weights=effect,minlength=len(q))
        count=np.bincount(i,weights=ready,minlength=len(q))
        outputs.append(agg/np.sqrt(2.+count))
    return outputs
class Transfer:
    def __init__(self):self.pool=[]
    def __call__(self,b,a,base,v):
        v,_=baseline(b,a,base,v)
        m,q,c=tokens(b,a)
        scores=dict(modifiers=v,word=v,query_word=v)
        days=SPEC['schedule'][b.d.name]
        if days:
            word,cat,context=estimate([self.pool[i] for i in days],m,q,c)
            for k,x in zip(scores,[.16*word+.20*cat+.20*context,.28*word,.37*context]):
                scores[k]=v+np.clip(x,-.12,.12)
            write(OUT/f'coverage_{b.d.name}.json',{k:int((x!=v).sum()) for k,x in scores.items()})
        if int(b.d.name)<3:self.pool.append(aggregates(b,a,v,m,q,c))
        return scores|{'v67':v}
if __name__=='__main__':
    experiment('v75/modifiers.py',SPEC,Transfer(),OUT)
    compare(OUT,['modifiers','word','query_word'])
