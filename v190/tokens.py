"""Corpus-free lexical IDs. No frequency estimates, labels or cross-day fitting."""
from pathlib import Path
import numpy as np,pandas as pd,os,re,json,hashlib
from functools import lru_cache
from zlib import crc32
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v190/tokens'
TEMP=Path(os.environ.get('AVITO_TEXT_CACHE','/dev/shm/avito190'))
TOKEN=re.compile(r'[а-яa-z0-9]+')
H=65536
LENGTHS={'query':8,'title':14}
DROP=set('на для из в и к по с со а под у о за до от или без под во'.split())
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
@lru_cache(maxsize=175000)
def encode_token(s):
    stem=s[:6] if len(s)>6 and s.isalpha() else s
    word=crc32(b'w'+stem.encode())%H+1
    lead=crc32(b'f'+s[:4].encode())%(H//2)+H+1
    tail=crc32(b't'+s[-4:].encode())%(H//2)+H+H//2+1
    return word,lead,tail
@lru_cache(maxsize=90000)
def encode(s,lim):
    terms=TOKEN.findall(s.lower().replace('ё','е'))
    terms=[w for w in terms if w not in DROP] or terms
    return np.array([encode_token(w) for w in terms[:lim]],dtype='int32').reshape(-1,3)
def build(part):
    TEMP.mkdir(exist_ok=True,parents=True,mode=0o700)
    OUT.mkdir(exist_ok=True,parents=True)
    file=ROOT/f'data/{part}.csv.gz'
    n=len(np.load(ROOT/f'cache/g_{part}.npy',mmap_mode='r'))
    group=np.load(ROOT/f'cache/g_{part}.npy',mmap_mode='r')
    assert group.min()==0 and np.all(np.diff(group)>=0)
    prefix=TEMP/f'{part}'
    base=dict(file=sha(file),source=sha(__file__),rows=n)
    status=prefix.with_suffix('.json')
    if status.exists():
        info=json.loads(status.read_text())
        if info['input']==base and all((TEMP/f'{part}_{k}.npy').is_file() and sha(TEMP/f'{part}_{k}.npy')==info[k] for k in LENGTHS):
            print('reused',part,flush=True)
            return
    arrays={k:np.lib.format.open_memmap(TEMP/f'{part}_{k}.tmp',mode='w+',dtype='int32',shape=(n if k=='title' else int(group[-1])+1,L,3)) for k,L in LENGTHS.items()}
    at=0
    last=None
    for df in pd.read_csv(file,usecols=list(LENGTHS),chunksize=100000,keep_default_na=False):
        g=group[at:at+len(df)]
        for col,lim in LENGTHS.items():
            texts=df[col].to_numpy()
            if col=='query':
                first=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
                texts1=texts[first]
                assert np.all(texts==texts1[g-g[0]])
                assert last is None or g[0]!=group[at-1] or texts1[0]==last
                last=texts1[-1]
                texts=texts1
            ix,words=pd.factorize(texts,sort=False)
            x=np.zeros((len(words),lim,3),dtype='int32')
            for i,t in enumerate(words):
                r=encode(t,lim)
                x[i,:len(r)]=r
            pos=at if col=='title' else g[0]
            arrays[col][pos:pos+len(ix)]=x[ix]
        at+=len(df)
        if at%500000==0:print(part,at,flush=True)
    assert at==n
    info=dict(input=base)
    for k,v in arrays.items():
        v.flush()
        target=TEMP/f'{part}_{k}.npy'
        (TEMP/f'{part}_{k}.tmp').replace(target)
        info[k]=sha(target)
    status.write_text(json.dumps(info,indent=2)+'\n')
    (OUT/f'{part}.json').write_text(status.read_text())
    print('done',part,at,flush=True)
if __name__=='__main__':build('train')
