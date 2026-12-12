"""Explicit purchase constraints in the query and the title, including pre-owned goods and adoption."""
import re
from functools import lru_cache
from v138.cache import trial,ROOT,np,pd,write,digest
OUT=ROOT/'results_v145/condition'
NAMES=['match','condition','free']
PATTERNS=[
    r'б[ /\\.\-]*у|из рук в руки|с пробегом|с рук|подержанн(?:ый|ая|ое|ые)|с разбора|как нов(?:ый|ая|ое|ые)',
    r'нов(?:ый|ая|ое|ые)|запечатан\w*|не распакован\w*|не вскры\w*|не использова\w*|с бирк\w*|не ношен\w*',
    r'даром|отдам|в добрые руки|бесплатно|в хорошие руки|ищ\w* дом|в дар|в заботливые руки|ищ\w* хозя\w*',
    r'на запчасти|под восстановление|на разбор|нерабочи\w*|разбит\w*|не включается|не работает|сломан\w*|с дефект\w*']
PATTERN=re.compile(r'(?<!\w)(?:'+'|'.join(f'(?P<g{i}>{p})' for i,p in enumerate(PATTERNS))+r')(?!\w)')
SPEC=dict(primary='match',anchor='V109',patterns=PATTERNS,
    hypothesis='When the shopper explicitly asks for pre-owned, new, free or defective goods an exact requested condition is stronger evidence than an implicit match. Unlike V29 ignore offers if the query does not specify condition.',
    rule='Increase explicit shared condition by 0.1. Penalize direct new/used conflict by 0.14. Require a matching alternative for a conflict. Exempt new year, already viewed, and ambiguous conditions. Controls split free/adoption from condition.',
    gate='Positive early D3, at least three D3 folds, D4, all, late, weighted late and all vs V109. Reused dates. Report direct contacts and stress before any selection.')

@lru_cache(180000)
def flags(x):
    t=x.lower().replace('ё','е').replace('новый год','').replace('новая коллекция','')
    mask=0
    for m in PATTERN.finditer(t):mask|=1<<int(m.lastgroup[1])
    return mask

def build(part):
    pieces=[]
    for x in pd.read_csv(ROOT/f'data/{part}.csv.gz',usecols=['query','title'],keep_default_na=False,chunksize=100000):
        i,u=pd.factorize(x['query'])
        q=np.fromiter(map(flags,u),np.uint8)[i]
        ok=q>0
        t=np.zeros_like(q)
        t[ok]=np.fromiter(map(flags,x.title[ok]),np.uint8)
        pieces.append((q<<4)|t)
    data=np.concatenate(pieces)
    assert len(data)==len(np.load(ROOT/f'cache/g_{part}.npy',mmap_mode='r'))
    OUT.mkdir(parents=True,exist_ok=True)
    np.save(OUT/f'{part}.npy',data)

def edits(b,a,data):
    q=data>>4;t=data&15
    shared=q&t
    used=(q&3)==1;new=(q&3)==2
    exact=((used&((t&3)==1))|(new&((t&3)==2)))
    direct=np.repeat(np.logical_or.reduceat(exact,b.starts),b.sizes)
    conflict=direct&((used&((t&3)==2))|(new&((t&3)==1)))
    any_defect=(shared&8)>0
    condition=(.10*(exact|any_defect)-.14*conflict)*(a[:,8]==0)
    free=.10*((shared&4)>0)*(a[:,8]==0)
    return dict(match=condition+free,condition=condition,free=free)
def score(b,a,z):
    x=edits(b,a,np.load(OUT/'train.npy',mmap_mode='r')[b.d.rows])
    write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int(np.count_nonzero(d)),queries=int(np.logical_or.reduceat(d!=0,b.starts).sum())) for k,d in x.items()})
    return {k:z+d for k,d in x.items()}
if __name__=='__main__':
    assert [flags(x) for x in ['как новый','в добрые руки','Б/у','Новое','на запчасти','Новый год']]==[1,4,1,2,8,0]
    for part in ['train','test']:build(part)
    trial('v145/condition.py',SPEC,OUT,score,NAMES)
