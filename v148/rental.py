"""Separate a cheap, rental-only offer from goods in a purchase-like search."""
from functools import lru_cache
import re
import numpy as np

RENT=re.compile(r'(?<!\w)(?:аренд(?:а|у|ой|е|ы|овать|ую|уем|уется)|прокат(?:а|у|е|ом)?|напрокат|посуточн(?:о|ый|ая|ое|ые)|сдам|сдаю|сдается|сдаются|взять на время|на сутки|за сутки)(?!\w)')
ASK=re.compile(r'(?<!\w)(?:снять|сниму|возьму на время|снимать)(?!\w)')
SALE=re.compile(r'(?<!\w)(?:продажа|продажи|продажу|продам|продаю|продаем|продается|продаются|выкуп|выкупа|выкупом|купить|куплю)(?!\w)')
EXCLUDE=re.compile(r'(?<!\w)(?:без|не|после|из)\s+(?:прокат\w*|аренд\w*)|\b(?:сталь\w*|металл\w*|листовой|сортовой|горячекатан\w*|холоднокатан\w*)\s+прокат\b|\bпрокат\s+(?:сталь\w*|металл\w*|листовой|сортовой)\b')
HINT=re.compile('аренд|прокат|посуточн|сдам|сдаю|сдает|сдают|сдаёт|сутки|на время',re.I)

@lru_cache(maxsize=60000)
def request(text):
    s=text.casefold().replace('ё','е')
    return bool((RENT.search(s) or ASK.search(s)) and not EXCLUDE.search(s))

def title(text):
    if not HINT.search(text):return 0
    s=text.casefold().replace('ё','е')
    if not RENT.search(s):return 0
    if SALE.search(s) or EXCLUDE.search(s):return 2
    return 1

def changes(b,a,offers,asks):
    single=offers==1
    clean=(offers==0)&(a[:,1]>0)&np.isfinite(a[:,1])
    count=np.add.reduceat(single,b.starts,dtype=np.int64)
    usual=np.add.reduceat(clean,b.starts,dtype=np.int64)
    explicit=np.logical_or.reduceat(asks,b.starts)
    unseen=~(a[:,8]>0)
    allowed=single&unseen&(a[:,3]!=116)
    rare=allowed&np.repeat((count>0)&(4*count<=b.sizes)&(usual>=3)&~explicit,b.sizes)
    low=np.zeros(len(a),bool)
    for g in np.flatnonzero(np.logical_or.reduceat(rare,b.starts)):
        start=b.starts[g]
        sl=slice(start,start+b.sizes[g])
        prices=a[sl,1].astype(float)
        median=np.median(prices[clean[sl]])
        low[sl]=(prices>0)&(prices<=.25*median)
    cheap=-.20*(rare&low)
    requested=allowed&np.repeat(explicit&(usual>0),b.sizes)
    return dict(cheap=cheap,minority=-.20*rare,intent=cheap+.12*requested)

def check():
    cases=[('Аренда PS5',1),('Прокат мужских костюмов',1),('Сдам велосипед',1),
           ('Платье напрокат',1),('PS5 аренда и продажа',2),('Продам или сдам в аренду',2),
           ('Компрессор после проката',2),('Не аренда',2),('Листовой прокат',2),
           ('Осушитель 60 литров в сутки',0),('Ханна Арендт',0),('Металлопрокат',0),
           ('аренда с выкупом',2),('Сдаётся в аренду',1)]
    for t,k in cases:assert title(t)==k,(t,title(t))
    assert request('Взять в аренду') and request('сниму самокат') and not request('ps 5')
    from types import SimpleNamespace
    b=SimpleNamespace(starts=np.arange(0,35,5),sizes=np.full(7,5))
    x=np.zeros((35,9))
    x[:,1]=np.tile([25.,110.,100.,80.,100.],7)
    x[5,1]=26.
    x[10,8]=1
    x[15,3]=116
    offers=np.tile([1,0,0,0,0],7)
    offers[21]=1
    asks=np.r_[np.zeros(25,bool),np.ones(5,bool),np.zeros(5,bool)]
    offers[30]=2
    values=changes(b,x,offers,asks)
    np.testing.assert_array_equal(np.flatnonzero(values['cheap']),[0])
    np.testing.assert_array_equal(np.flatnonzero(values['minority']),[0,5])
    np.testing.assert_array_equal(np.flatnonzero(values['intent']),[0,25])
    assert values['intent'][25]==.12
    return len(cases)
if __name__=='__main__':print(check())
