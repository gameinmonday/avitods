"""Do not treat an unusually cheap sample, packaging or imitation as the requested original."""
from functools import lru_cache
import re
from v151.context import ROOT,trial,write,digest,pd,np,against,current
OUT=ROOT/'results_v154/authentic'
NAMES=['selective','explicit','all_mentions']
PATTERNS=[
r'оригинал(?:ы|ьн(?:ый|ая|ое|ые))?|original|подлинни(?:к|ки)|аутентичн\w*',
r'реплик[аиу]|копи[яию]|подделк[аиу]|аналог(?:и)?|имитаци[яию]|муляж\w*|неоригинал\w*|не оригинал\w*|репродукци[ияю]|макет(?:ы)?|replica',
r'пробник\w*|отливант\w*|распив\w*|на разлив|на розлив|отлив\b|пробн(?:ый|ая) (?:образец|версия)|тестер(?:ы)?|миниатюр[ауы]|декант\w*',
r'пуст(?:ая|ой|ые|ое) (?:короб\w*|упаков\w*|флакон\w*|банк\w*|бутыл\w*)|только (?:короб\w*|упаков\w*|флакон\w*)|(?:коробк[аиу]|упаковк[аиу]) от']
SPEC=dict(primary='selective',anchor='V150 both',patterns=PATTERNS,base=digest(ROOT/'v151/context.py'),
    hypothesis='A low price for packaging, a sample or a replica may draw a good score even when the buyer asks for an original product. Require a plausible ordinary offer in the same slate.',
    rule='Ignore previously viewed items, ambiguous or negated terms. Lower such an offer by .20 when its price is <=1/4 the ordinary median and it is rare, or when original is explicit. Explicit-only and all-mentions controls. A matching requested format is never penalized.',
    gate='Early D3 3/5 D4 all late weighted late and all positive vs V150. Review direct contacts and robustness tests, reused dates.')
RX=[re.compile(r'(?<!\w)(?:'+r+r')(?!\w)') for r in PATTERNS]
IGNORE=re.compile(r'(?<!\w)(?:не|без) (?:копи\w*|реплик\w*|поддел\w*|аналог\w*|муляж\w*|пробник\w*|отливант\w*)')
@lru_cache(180000)
def flags(t):
    s=IGNORE.sub('',t.casefold().replace('ё','е'))
    if 'не оригинал' in s:s=s.replace('не оригинал','неоригинал')
    return sum(1<<i for i,r in enumerate(RX) if r.search(s))
def prepare():
    a=[]
    for x in pd.read_csv(ROOT/'data/train.csv.gz',usecols=['title','query'],keep_default_na=False,chunksize=100000):
        cols=[]
        for col in ['query','title']:
            i,terms=pd.factorize(x[col])
            cols.append(np.fromiter(map(flags,terms),np.uint8)[i])
        a.append((cols[0]<<4)|cols[1])
    OUT.mkdir(parents=True,exist_ok=True)
    np.save(OUT/'train.npy',np.concatenate(a))
def scoring(b,a,z):
    base,_,_,_=current(b,a,z)
    raw=np.load(OUT/'train.npy',mmap_mode='r')[b.d.rows]
    q=raw>>4;t=raw&15
    # An original perfume can also be a sample. Conflict is ambiguous only for imitation.
    special=((t&14)>0)&((t&3)!=3)
    full=(~special)&(a[:,1]>0)
    ordinary=np.add.reduceat(full,b.starts,dtype=np.int64)
    few=np.add.reduceat(special,b.starts,dtype=np.int64)*4<=b.sizes
    ok=special&((q&14)==0)&(a[:,8]==0)&np.repeat(ordinary>=3,b.sizes)
    low=np.zeros_like(ok)
    for j in np.flatnonzero(np.logical_or.reduceat(ok,b.starts)&few):
        k=slice(b.starts[j],b.starts[j]+b.sizes[j])
        low[k]=(a[k,1]>0)&(a[k,1]<=np.median(a[k,1][full[k]])/4)
    conflict=((q&1)>0)&((t&2)>0)
    edits=dict(selective=ok&(low|conflict),explicit=ok&conflict,all_mentions=ok)
    write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int(x.sum()),slates=int(np.logical_or.reduceat(x,b.starts).sum())) for k,x in edits.items()})
    return {k:base-.20*x for k,x in edits.items()}
if __name__=='__main__':
    assert [flags(t) for t in ['оригинал','Не копия','не оригинал','Коробка от iPhone','Отливант']]==[1,0,2,8,4]
    prepare()
    trial('v154/authentic.py',SPEC,OUT,scoring,NAMES)
    against(OUT,NAMES)
