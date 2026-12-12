"""Bind an explicit model suffix to one numeric core without a mandatory brand dictionary."""
from functools import lru_cache
from pathlib import Path
import re
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v166/suffix'
ALIASES={'про':'pro','макс':'max','ультра':'ultra','плюс':'plus','мини':'mini','супер':'super',
    'лайт':'lite','слим':'slim','ти':'ti','тi':'ti','промакс':'promax','проmax':'promax','proмакс':'promax',
    'эир':'air','эйр':'air','дижитал':'digital','фэт':'fat','фе':'fe','+':'plus','про+':'proplus'}
NAMED=set('pro max ultra plus mini super lite slim ti air digital fat fe se oled turbo xt xtx gre xl neo sport extreme prime'.split())
CHIP=set('k f kf ks x xf g ge h hk hx hs hf u e p t s v'.split())
UNITS=set('gb tb mb gbps rpm mah kg hz w mm cm m ft kw oz l ml v pc pcs inch ah ahz'.split())
DOUBLE={('pro','max'),('pro','plus'),('ti','super'),('pro','xl'),('slim','digital'),('pro','digital')}
MERGED={a+b:(a,b) for a,b in DOUBLE}
TOKEN=re.compile(r'\d+|[a-zа-я]+|\+')
def parse(text):
    text=text.casefold().replace('ё','е')
    tokens=list(TOKEN.finditer(text))
    for i,match in enumerate(tokens):
        number=match.group()
        if not number.isdigit() or len(number)>6:continue
        seq=()
        if i+1<len(tokens):
            next_token=tokens[i+1]
            t=next_token.group()
            glued=next_token.start()==match.end()
            w=ALIASES.get(t,t)
            if w in MERGED:seq=MERGED[w]
            elif w in NAMED and (t!='+' or glued):
                seq=(w,)
                if i+2<len(tokens):
                    nxt=tokens[i+2].group()
                    if (w,ALIASES.get(nxt,nxt)) in DOUBLE:
                        seq=(w,ALIASES.get(nxt,nxt))
            elif len(number) in (4,5) and w in CHIP:
                if w=='x' and text[next_token.start():].startswith('x3d'):seq=('x3d',)
                elif i+2<len(tokens) and tokens[i+2].group().isdigit() and w=='x':continue
                else:seq=(w,)
            elif glued and len(number)>=2 and w.isascii() and w.isalpha() and len(w)<=3 and w not in UNITS:
                if w in ('r','x','k','d','g','b') and len(number)<4:continue
                if i+2<len(tokens) and tokens[i+2].group().isdigit() and tokens[i+2].start()==next_token.end():continue
                seq=(w,)
        yield number,seq

@lru_cache(maxsize=80000)
def request(text):
    if not any(c.isdigit() for c in text):return None
    variants={(n,q) for n,q in parse(text) if q}
    if len(variants)!=1:return None
    n,q=next(iter(variants))
    family=1 if q[0] in NAMED else 2 if len(n) in (4,5) and q[0] in CHIP|{'x3d'} else 3
    return n,q,family

def classify(key,title):
    number,asked,family=key
    suffixes={q for n,q in parse(title) if n==number}
    if not suffixes:return 0
    if asked in suffixes:return 1
    if suffixes=={()}:return 2
    if any(q and q==asked[:len(q)] for q in suffixes):return 3
    if any(asked==q[:len(asked)] for q in suffixes):return 4
    return 5

def check():
    rows=[('айфон 13 про макс','Apple iPhone 13ProMax',1),('iPhone13 Pro Max','Айфон 13, 256 Гб',2),
        ('айфон 13 про макс','iPhone 13 Pro',3),('13 Pro','Айфон 13 про макс',4),
        ('13 Pro','Айфон 13 Mini',5),('13 Pro','iPhone 14 Pro',0),('i5 11400f','i5 11400',2),
        ('i9-11900K','i9 11900KF',5),('5800x3d','AMD Ryzen 7 5800X3D',1),('rtx 4070Ti Super','rtx 4070 ti',3),
        ('PS5 Slim','Playstation 5 Pro',5),('PS5 Slim','случайный номер 55 Slim',0),('aoc 700bt','JBL 700 BT',2)]
    for q,t,expect in rows:assert classify(request(q),t)==expect,(q,t,request(q),classify(request(q),t))
    for q in ('матрас 180x200','платье 104 размер','джинсы 29','диск 512gb','одежда 4 года','iphone 14','Xiaomi 4k'):
        assert request(q) is None,(q,request(q))

def build():
    check()
    OUT.mkdir(parents=True,exist_ok=True)
    data=[]
    for f in pd.read_csv(ROOT/'data/train.csv.gz',usecols=['query','title'],dtype=str,keep_default_na=False,chunksize=125000):
        x,q=pd.factorize(f['query'])
        keys=[request(t) for t in q]
        typ=np.array([k[2] if k else 0 for k in keys],dtype=np.uint8)[x]
        titles=f.title.to_numpy()
        y=np.zeros(len(f),np.uint8)
        for i in np.flatnonzero(typ):y[i]=classify(keys[x[i]],titles[i])
        data.append(typ*10+y)
    values=np.concatenate(data)
    assert len(values)==len(np.load(ROOT/'cache/g_train.npy',mmap_mode='r'))
    np.save(OUT/'train.npy',values)
    print('feature counts',np.bincount(values),flush=True)
if __name__=='__main__':build()
