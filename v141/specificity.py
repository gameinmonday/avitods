"""Separate short generic queries and detailed requests when a product noun is governed."""
from v138.cache import trial,ROOT,np,write,digest,array
from v139.dominance import MORPH
OUT=ROOT/'results_v141/specificity'
NAMES=['short','single','detail']
SPEC=dict(primary='short',anchor='V109 veto',morph=digest(MORPH/'train.npy'),source=digest(ROOT/'v134/grammar.py'),
   hypothesis='In a short query a preposition taking the requested noun can reverse what is for sale. With a long query, attributes and model numbers may instead specify exactly such an accessory.',
   rule='V134 strict only for requests with one or two tokens per original text features. Controls separate one token and three or more tokens. No new magnitude fitting.',
   gate='Early, D3 with 3/5, D4, late, all and shifted late and all positive vs V109. Check actual contacts then stress and embargo. Prior experiments conducted on these dates.')
def changes(b,a,role,count):
    direct=np.repeat(np.logical_or.reduceat(role==1,b.starts),b.sizes)
    d=-.14*((role==2)&(a[:,8]==0)&direct)
    return dict(short=d*(count<=2),single=d*(count==1),detail=d*(count>2))
def scoring(b,a,z):
    role=np.load(MORPH/'train.npy',mmap_mode='r')[b.d.rows]
    count=array(b,'text')[:,2]
    assert np.all(np.floor(count)==count) and (count>=0).all()
    d=changes(b,a,role,count)
    write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int((x!=0).sum()),queries=int(np.logical_or.reduceat(x!=0,b.starts).sum())) for k,x in d.items()})
    return {k:z+x for k,x in d.items()}
if __name__=='__main__':trial('v141/specificity.py',SPEC,OUT,scoring,NAMES)
