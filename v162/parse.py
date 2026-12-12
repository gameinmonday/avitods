"""Marketplace product labels for the intended audience, not buyer attributes."""
import re
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import pymorphy3
from v34.style import SHOE

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v162/audience'
MORPH=pymorphy3.MorphAnalyzer()
BOY,GIRL,YOUNG,ADULT,MIXED,TEEN=1,2,4,8,16,32
OPPOSITE,STAGE,FAR,COMPATIBLE,NEAR,EXPLICIT=1,2,4,8,16,32
TOKEN=re.compile('[а-яa-z]+')
LEXICON={}


def norm(s):
    return s.casefold().replace('ё','е')


def register(mask,lemmas,literal):
    for w in lemmas.split():
        found=False
        for p in MORPH.parse(w):
            if p.tag.POS not in ('NOUN','ADJF') or norm(p.normal_form)!=w:continue
            found=True
            for form in p.lexeme:
                if form.tag.POS not in ('NOUN','ADJF'):continue
                t=norm(form.word)
                if len(t)>=3:LEXICON[t]=LEXICON.get(t,0)|mask
        if not found:raise ValueError(w)
    for t in literal.split():
        LEXICON[t]=LEXICON.get(t,0)|mask


register(BOY|YOUNG,'мальчик мальчишка пацан мальчишеский','boy boys boyish мальчиковый мальчиковая мальчиковые')
register(GIRL|YOUNG,'девочка девчонка девчушка','girl girls девчачья девчачие девчачий девочковый девочковые')
register(BOY|ADULT,'мужчина мужской','man men mens male мужск')
register(GIRL|ADULT,'женщина женский','woman women womens female женск')
register(BOY,'юноша','')
register(GIRL,'девушка','')
register(YOUNG,'ребенок детский дошкольник малыш младенец школьник новорожденный','kids kid children child baby toddler детск')
register(TEEN,'подросток подростковый','teen teens jr junior')
register(ADULT,'взрослый','adult adults')
register(MIXED,'','унисекс unisex')
# Exclude titles with explicit negation and words likely referring to a brand or store.
IGNORE=re.compile(r'\b(?:детск\w* (?:мир|сад|дом)(?!\w)|не (?:детск|мужск|женск|взросл)\w*)')
AGE=re.compile(r'(?<![\w.,])(\d{1,2})(?:\s*[-–—]\s*(\d{1,2}))?\s*(лет|года?|месяц(?:а|ев)?|мес)(?!\w)')
NUMBER=re.compile(r'(?<![\w.,])(\d{2,3})(?!\d)(?!\s*(?:руб|₽|кг|шт|мм|год|лет|мес|%))')
HEIGHT=set(range(50,165,6))
# Approximate children's clothing labels only. Wide uncertainty bands are intentional.
MONTHS=[0,3,6,9,12,18,24,36,48,60,72,84,96,108,120,132,144,156,168]
SIZES=[50,62,68,74,80,86,92,98,104,110,116,122,128,134,140,146,152,158,164]


@lru_cache(300000)
def profile(text,cat):
    s=IGNORE.sub(' ',norm(text))
    flags=0
    for word in TOKEN.findall(s):flags|=LEXICON.get(word,0)
    sex=flags&3
    if sex==3 or flags&MIXED:sex=0
    stage=flags&(ADULT|YOUNG)
    if stage==(ADULT|YOUNG) or flags&TEEN:stage=0
    age=height=None
    if cat==29 and not SHOE.search(s):
        ages=[]
        for start,end,unit in AGE.findall(s):
            multiplier=1 if unit.startswith('мес') else 12
            low,high=int(start)*multiplier,int(end or start)*multiplier
            if 0<=low<=high<=168 and high-low<=36:
                ages.extend([low,high])
        if ages and max(ages)-min(ages)<=36:
            age=tuple(np.interp([min(ages),max(ages)],MONTHS,SIZES))
        size=[int(x) for x in NUMBER.findall(s) if int(x) in HEIGHT]
        if size and max(size)-min(size)<=18:
            height=(min(size),max(size))
        if (height or age) and not (flags&TEEN):
            stage=YOUNG if not (flags&ADULT) else 0
    return sex,stage,age,height


def overlap(age,size):
    if age is None or size is None:return 0
    distance=max(age[0]-size[1],size[0]-age[1],0.)
    return FAR if distance>18 else NEAR if distance<=6 else 0


def evidence(query,title,cat):
    sex,stage,age,height=profile(query,cat)
    if not (sex or stage or age or height):return 0
    other_sex,other_stage,other_age,other_height=profile(title,cat)
    conflict=(OPPOSITE if sex and other_sex and sex!=other_sex else 0)
    if stage and other_stage and other_stage!=stage:
        conflict |= STAGE
    # A simultaneous age and height on one side is ambiguous for cross-unit matching.
    scale=0
    if age is not None and height is None and other_age is None:
        scale=overlap(age,other_height)
    if height is not None and age is None and other_height is None:
        scale=overlap(other_age,height)
    if conflict or scale==FAR:
        return conflict|(scale&FAR)
    same_sex=sex and other_sex==sex
    same_stage=stage and other_stage==stage
    compatible=COMPATIBLE if same_sex or same_stage else 0
    specific=EXPLICIT if same_sex and same_stage else 0
    return compatible|specific|scale


def check():
    samples=[('куртка для девочки','Женская куртка',27,STAGE),
             ('обувь для мальчика','Ботинки для девочек',29,OPPOSITE),
             ('велосипед детский','Велосипеды для взрослых',39,STAGE),
             ('женские кроссовки','Для мальчиков',27,STAGE|OPPOSITE),
             ('шлем мужской','Шлем унисекс',39,0),
             ('велосипед взрослый','Детские и взрослые велосипеды',39,0),
             ('кеды для деток','Кеды женские',29,0),
             ('комбинезон на 9 месяцев','Комбинезон 74',29,NEAR|COMPATIBLE),
             ('комбинезон на 9 месяцев','Комбинезон 104',29,FAR),
             ('куртка мальчику на 128','Для мальчика 8 лет',29,NEAR|COMPATIBLE|EXPLICIT),
             ('шапка для детей','Шапка детская',29,COMPATIBLE),
             ('костюм для девочки','Костюм девочкам',29,COMPATIBLE|EXPLICIT)]
    for q,t,c,expected in samples:
        assert evidence(q,t,c)==expected,(q,t,evidence(q,t,c),expected,profile(q,c),profile(t,c))


def prepare(part):
    check()
    total=len(np.load(ROOT/f'cache/g_{part}.npy',mmap_mode='r'))
    values=np.empty(total,np.uint8)
    start=0
    for frame in pd.read_csv(ROOT/f'data/{part}.csv.gz',usecols=['query','title','category'],keep_default_na=False,chunksize=100000):
        n=len(frame)
        values[start:start+n]=np.fromiter((evidence(q,t,c) for q,t,c in zip(frame['query'],frame.title,frame.category)),np.uint8,count=n)
        start+=n
    assert start==total
    OUT.mkdir(exist_ok=True,parents=True)
    np.save(OUT/f'{part}.npy',values)
    print(part,dict(zip(*[x.tolist() for x in np.unique(values,return_counts=True)])),flush=True)


if __name__=='__main__':
    for part in ['train','test']:prepare(part)
