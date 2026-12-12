"""Canonicalize product units and title word order, independently in each slate."""
import re
from functools import lru_cache
from decimal import Decimal
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v187/units'
UNITS={}
for name,mult,words in [
    ('mm',1,'мм mm миллиметр миллиметра миллиметров'),('mm',10,'см cm сантиметр сантиметра сантиметров'),
    ('mm',1000,'м m метр метра метров'),('ml',1,'мл ml миллилитров'),('ml',1000,'л l литр литра литров'),
    ('g',1,'г гр g грамм грамма граммов'),('g',1000,'кг kg килограмм килограмма килограммов'),
    ('pcs',1,'шт штук штука штуки pcs'),('rub',1,'₽ руб рубль рубля рублей'),
    ('w',1,'вт w ватт'),('w',1000,'квт kw киловатт'),('gb',1,'gb гб гигабайт'),
    ('inch',1,'дюйм дюймов дюйма'),('mah',1,'mah мач'),('v',1,'вольт v')]:
    for word in words.split():UNITS[word]=(name,mult)
QTY=re.compile(r'(?<![а-яa-z0-9])([0-9]+(?:[.,][0-9]+)?)\s*('+'|'.join(UNITS)+r')(?![а-яa-z0-9])')
TOKEN=re.compile('[а-яa-z0-9]+')
RUS=re.compile('^[а-я]{7,}$')
DIGIT=re.compile('[0-9]')
STOP=set('купить продажа продам продаю новые новая новый новое есть в наличии доставка доставкой по для на с от и со из а'.split())
def quantity(m):
    name,mult=UNITS[m[2]]
    x=Decimal(m[1].replace(',','.'))*mult
    s=format(x,'f')
    if '.' in s:s=s.rstrip('0').rstrip('.')
    return ' amount'+s.replace('.','p')+'u'+name+' '
def eligible(tokens):
    return len(tokens)>=3 and sum(t.isalpha() and len(t)>=3 for t in tokens)>=2

@lru_cache(maxsize=75000)
def keys(title):
    s=title.lower().replace('ё','е')
    raw=TOKEN.findall(s)
    if len(raw)<3:return ('',)*4
    origin=' '.join(raw)
    bag=' '.join(sorted(raw)) if eligible(raw) else ''
    words=TOKEN.findall(QTY.sub(quantity,s)) if DIGIT.search(s) else raw
    units=' '.join(sorted(words)) if eligible(words) else ''
    focus=[(t[:6] if RUS.fullmatch(t) else t) for t in words if t not in STOP]
    stem=' '.join(sorted(focus)) if eligible(focus) else ''
    return origin,bag,units,stem

def check():
    ref=keys('Садовый шланг 1,5 м')
    assert ref[2]==keys('Шланг садовый 150 см')[2]==keys('Шланг 1500мм садовый')[2]!=''
    assert ref[2]!=keys('Садовый шланг 15 м')[2]
    assert keys('Крепёж алюминиевый 010шт')[2]==keys('алюминиевый крепеж 10 штук')[2]!=''
    assert keys('Банка алюминиевая 2 л')[2]!=keys('Банка алюминиевая 2 кг')[2]
    assert keys('шланг короткий черный')[1]==keys('короткий черный шланг')[1]!=''
    assert keys('шланг короткий черный')[1]!=keys('шланг короткий черный черный')[1]
    assert not keys('Блок 20 мм')[2]
    assert keys('Новая машинка для стрижки собак')[3]==keys('машинка стрижки собак')[3]!=''
    assert keys('Чехол iphone 11pro')[2]!=keys('Чехол iphone 12pro')[2]
def encode(days,part='train'):
    check()
    dd=np.load(ROOT/f'cache/day_{part}.npy',mmap_mode='r')
    gg=np.load(ROOT/f'cache/g_{part}.npy',mmap_mode='r')
    xx=np.zeros((len(dd),4),dtype=np.int32)
    active=np.isin(dd,days)
    # Title ids need only be unique within a slate. Never split one across batches.
    start=0;carry=np.empty(0,dtype=object)
    for chunk in pd.read_csv(ROOT/f'data/{part}.csv.gz',usecols=['title'],keep_default_na=False,chunksize=100000):
        titles=np.concatenate([carry,chunk.title.to_numpy()])
        end=start+len(titles)
        if end<len(gg) and gg[end-1]==gg[end]:
            end=start+np.searchsorted(gg[start:end],gg[end])
        local=np.flatnonzero(active[start:end])
        if len(local):
            ids,values=pd.factorize(titles[local],sort=False)
            encoded=[keys(t) for t in values]
            for j,strings in enumerate(zip(*encoded)):
                code,_=pd.factorize(np.asarray(strings,dtype=object),sort=False)
                code=np.where(np.asarray(strings,dtype=object)=='',0,code+1)
                xx[start+local,j]=code[ids]
        carry=titles[end-start:]
        start=end
    assert start==len(gg) and len(carry)==0 and not xx[~active].any()
    keys.cache_clear()
    return xx

def flags(b,a,x):
    from v183.duplicate import shifts,WORDS
    part='test' if b.d.name=='test' else 'train'
    orig=np.load(WORDS/f'signatures_{part}.npy',mmap_mode='r')[b.d.rows,0]
    clean=(a[:,8]==0)&(a[:,1]>0)&(shifts(b,a,orig)['expensive']==0)
    frame=pd.DataFrame(dict(g=b.d.group,p=a[:,1],raw=x[:,0],bag=x[:,1],unit=x[:,2],core=x[:,3]))
    seen=np.zeros(len(a),bool)
    for k in ['bag','unit','core']:
        gb=frame.groupby(['g',k],sort=False)
        multiple=(frame[k].to_numpy()!=0)&(gb.raw.transform('nunique').to_numpy()>1)
        n=gb.p.transform('size').to_numpy()
        low=gb.p.transform('min').to_numpy();hi=gb.p.transform('max').to_numpy()
        available=multiple&clean
        yield k,dict(clean=available,extended=available&~seen,large=n>=3,common=low==hi,pricy=a[:,1]>low)
        seen|=multiple
