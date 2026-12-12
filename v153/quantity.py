"""Distinguish an exact count, a set, a mixed lot and bulk pricing."""
import re
from functools import lru_cache
import numpy as np
SET=256
LOT=512
BULK=1024
SINGLE_PRICE=2048
RETAIL=4096
COUNT_MASK=255
WORDS={n:i for i,group in enumerate([[],['одна','один','одно'],['две','два'],['три'],['четыре'],['пять'],['шесть'],['семь'],['восемь'],['девять'],['десять']]) for n in group}
UNIT=r'(?:шт|штук(?:и|а|у)?|предмет(?:а|ов)?|единиц(?:а|ы|у)?)'
COUNT=re.compile(r'(?<![\w.,/\-])([1-9]\d{0,2}|'+'|'.join(WORDS)+r')\s*'+UNIT+r'(?!\w)')
PAIR=re.compile(r'\b(?:за пару|парой|парою|пара|по две|обе|оба)\b')
EXCLUDE_PAIR=re.compile(r'\b(?:вит\w*|главн\w*|поршнев\w*|валютн\w*)\s+пар\w*\b|\b\d+\s+пар\w*\b')
COLLECTION=re.compile(r'\b(?:комплект(?:ом|а|ы|ов)?|набор(?:ом|ы|а|ов)?|к[\-/]т|сет|гарнитур|в комплекте)\b')
EXCLUDE_SET=re.compile(r'\b(?:неполный|нет|без|не|не весь)\s+(?:набор|комплект)\w*\b')
MIXED=re.compile(r'\b(?:лот(?:ом|ы|а)?|пакетом|пакет (?:вещей|одежды|игрушек)|одним пакетом|скопом|все вместе|за все|за весь лот|за всех)\b')
WHOLESALE=re.compile(r'\b(?:опт|оптом|оптов\w*|мелкооптов\w*|крупнооптов\w*|партиями|партия|минимальн\w* заказ)\b|\bот\s+[2-9]\d*\s*шт\b|\bот\s+1\d+\s*шт\b')
RETAIL_RE=re.compile(r'\b(?:розниц\w*|розничн\w*|можно поштучно|можно по отдельности|не опт\w*)\b')
UNIT_PRICE=re.compile(r'\b(?:за|цена|по)\s*(?:(?:1|одну|одной|одна|один)\s*)?'+UNIT+r'\b|\bцена за (?:одну|один|одно|1)\b|\bпоштучно\b|/\s*шт\b')
HINT=re.compile(r'шт|предмет|единиц|пар|по две|обе|оба|комплект|набор|к[-/]т|сет|гарнитур|лот|пакет|скопом|вместе|за вс|опт|розни|отдельности|минимальн|цена за',re.I)
def parse(text):
    if not HINT.search(text):return 0
    text=' '.join(text.casefold().replace('ё','е').split())
    sale=bool(UNIT_PRICE.search(text))
    bulk=bool(WHOLESALE.search(text))
    flags=(BULK*bulk)|(SINGLE_PRICE*sale)|(RETAIL*bool(RETAIL_RE.search(text)))
    if COLLECTION.search(text) and not EXCLUDE_SET.search(text):flags|=SET
    if MIXED.search(text):flags|=LOT
    sizes=set()
    for m in COUNT.finditer(text):
        v=int(m[1]) if m[1].isdigit() else WORDS[m[1]]
        if v<=200 and not (sale and v==1) and not re.search(r'(?:от|до)\s*$',text[:m.start()]):sizes.add(v)
    if not sizes and PAIR.search(text) and not EXCLUDE_PAIR.search(text):sizes.add(2)
    if len(sizes)==1:flags|=next(iter(sizes))
    return flags
request=lru_cache(maxsize=60000)(parse)

def changes(b,a,q,t):
    qty=q&COUNT_MASK
    count=t&COUNT_MASK
    match_count=(qty>0)&(qty==count)
    match_group=((q&t&(SET|LOT|BULK))!=0)&(qty==0)
    matched=match_count|match_group
    wanted=((q&(SET|LOT))>0)|(qty>1)
    explicit=((qty>0)&(count>0)&(qty!=count))|(wanted&(count==1))
    overlap=np.repeat(np.logical_or.reduceat(matched,b.starts),b.sizes)
    contradiction=explicit&overlap&~matched
    unit=((t&SINGLE_PRICE)!=0)&((count>1)|((t&(SET|LOT))!=0)|wanted)
    bulk=(t&BULK)!=0
    priced=unit|bulk
    suspect=priced&((t&RETAIL)==0)&((q&BULK)==0)&(qty!=1)
    normal=~priced&np.isfinite(a[:,1])&(a[:,1]>0)
    cheap=np.zeros(len(a),bool)
    for g in np.flatnonzero(np.logical_or.reduceat(suspect,b.starts)):
        start=b.starts[g]
        ix=slice(start,start+b.sizes[g])
        prices=a[ix,1].astype(float)
        if normal[ix].sum()>=3:
            cheap[ix]=(prices>0)&(prices<=.50*np.median(prices[normal[ix]]))
    unseen=a[:,8]==0
    penalty=-.20*(unseen&(contradiction|(suspect&cheap)))
    match=.10*(unseen&matched&(penalty==0))
    return dict(quantity=match+penalty,match=match,penalty=penalty)

def check():
    cases=[('набор инструментов',SET),('комплект ковриков',SET),('куклы одним лотом',LOT),
           ('шины 4шт, цена за 1 шт',4|SINGLE_PRICE),('цена за пару',2),('главная пара',0),
           ('витая пара',0),('линзы две штуки',2),('стулья 6 шт',6),('iPhone 16 Pro',0),
           ('Штукатурка',0),('опт и розница',RETAIL|BULK),('от 10 шт',BULK),
           ('серьги 2 шт и кольцо 1 шт',0),('комплект 5 предметов',5|SET)]
    for t,code in cases:assert parse(t)==code,(t,parse(t),code)
    from types import SimpleNamespace
    b=SimpleNamespace(starts=np.array([0,5]),sizes=np.array([5,5]))
    a=np.zeros((10,9));a[:,1]=[40.,100.,100.,100.,100.,100.,100.,20.,10.,15.]
    q=np.array([4]*5+[0]*5)
    t=np.array([4|SINGLE_PRICE,4,2,0,0,0,0,0,BULK,RETAIL|BULK])
    np.testing.assert_array_equal(changes(b,a,q,t)['quantity'],[-.2,.1,-.2,0,0,0,0,0,-.2,0])
    return len(cases)
if __name__=='__main__':print(check())
