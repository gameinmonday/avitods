"""Check compatibility references to uninflected product names and model numbers."""
import re
from functools import lru_cache
from v134.grammar import norm,product,TOKEN,PREP,HOLD
from v149.reference import ROOT,parent,against,trial,write,digest,np,pd
OUT=ROOT/'results_v149/opaque'
NAMES=['model','all_names','strong']
PURPOSE=set('для к ко от без под на вместо for'.split())
STRONG={'для','for','к','ко','от','без','вместо'}
SPEC=dict(primary='model',anchor='V146 separate',source=digest(ROOT/'v149/reference.py'),
    hypothesis='Model names such as PS5 are not represented in the Russian paradigm. A title with an explicit compatibility preposition can describe a different product.',
    rule='Require a nonnumeric product token, no V134 query noun, no explicit preposition in the query, a direct alternative and no prior item view. Penalize compatibility mentions by .30. Primary requires digits in the query. Controls remove that condition or keep strong prepositions only. No weight search.',
    gate='Positive early, D3 including 3/5, D4, late, all, reweighted late and all vs V146. Inspect actions and stress, dates reused.')
@lru_cache(None)
def request(q):
    words=TOKEN.findall(norm(q))
    if not words or any(t in PREP or t=='for' for t in words) or product(q):return None
    tokens=[t for t in words if t not in HOLD]
    if not tokens or tokens[0].isdigit() or len(tokens[0])<2:return None
    return tokens[0],any(c.isdigit() for w in tokens for c in w)
def traits(q,t):
    def parse(term):
        if not term:return 0
        w,number=term
        tt=TOKEN.findall(norm(t))
        found=0
        for i,x in enumerate(tt):
            if x!=w:continue
            left=tt[max(i-2,0):i]
            prep=next((x for x in left[::-1] if x in PURPOSE),None)
            if prep is None:return 1
            found=max(found,2+int(prep in STRONG))
        return 0 if not found else found+4*int(number)
    return parse(request(q))
def prepare():
    arrays=[]
    for frame in pd.read_csv(ROOT/'data/train.csv.gz',usecols=['query','title'],keep_default_na=False,chunksize=125000):
        arrays.append(np.fromiter((traits(q,t) for q,t in zip(frame['query'],frame.title)),np.uint8,count=len(frame)))
    data=np.concatenate(arrays)
    assert len(data)==len(np.load(ROOT/'cache/g_train.npy',mmap_mode='r'))
    OUT.mkdir(parents=True,exist_ok=True)
    np.save(OUT/'train.npy',data)
def score(b,a,z):
    base,role,code=parent(b,a,z)
    x=np.load(OUT/'train.npy',mmap_mode='r')[b.d.rows]
    assert ((x==0)|(role==0)).all()
    direct=np.repeat(np.logical_or.reduceat(x==1,b.starts),b.sizes)
    penalty=-.30*(direct&(x%4>=2)&(a[:,8]==0))
    d=dict(model=penalty*(x>=4),all_names=penalty,strong=penalty*(x%4==3))
    write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int(np.count_nonzero(v)),queries=int(np.logical_or.reduceat(v!=0,b.starts).sum())) for k,v in d.items()})
    return {k:base+v for k,v in d.items()}
if __name__=='__main__':
    assert [traits('ps5',x) for x in ['Sony PS5','Игры для ps5','Игра на ps5','Игры для ps5 и ps5']]==[1,7,6,1]
    prepare()
    trial('v149/opaque.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
