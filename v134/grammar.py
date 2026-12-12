"""Distinguish product heads from grammatically dependent mentions in Russian."""
from functools import lru_cache
from pathlib import Path
import re
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pymorphy3

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results_v134/grammar'
M = pymorphy3.MorphAnalyzer()
NAMES = ['governed', 'strict', 'ambiguous']
SPEC = dict(primary='governed', anchor='V109 veto',
    hypothesis='A matching noun after a preposition or as the genitive complement of another product noun can describe compatibility rather than the product for sale.',
    lexicon=dict(pymorphy3=pymorphy3.__version__, russian_dictionary=M.dictionary.meta['source_revision']),
    rule='First dictionary common noun with nominative reading in the query, before prepositions. Generate the forms in its own paradigm. Penalize a title mentioning the product under a preposition or as a nonnominative genitive after an alternative nominative, only if a direct reading is available elsewhere in the slate. Skip previously viewed items. Penalty 0.14 score units.',
    controls='Strict requires preposition. Ambiguous also allows ambiguous genitive/plural forms after a competing noun, at half penalty.',
    gate='Positive early, D3 with at least three positive folds, D4, all, late and weighted all/late against V109. Then review direct contacts, stress and temporal gap on reused days.')
TOKEN = re.compile('[а-яa-z0-9]+')
CYR = re.compile('[а-я]{3,}')
PREP = set('для под на к ко от из у по в во с со без до перед при за над про вместо после'.split())
HOLD = set('купить куплю продам продажа продаю продается продаются авито бу нужен нужна нужны отдам есть'.split())
EXCLUDED = {'Name','Surn','Patr','Geox','Orgn','Abbr','Fixd'}
# Bit flags for possible cases of each surface form.
DIRECT, GEN, OBLIQUE = 1, 2, 4
# Codes cached per impression.
NONE, HEAD, PREPOSITION, DEPENDENT, POSSIBLE = range(5)


def norm(text):
    return text.lower().replace('ё','е')


@lru_cache(None)
def noun(word):
    if word in HOLD or not CYR.fullmatch(word) or not M.word_is_known(word):
        return None
    for p in M.parse(word):
        if p.tag.POS=='NOUN' and p.tag.case=='nomn' and not (p.tag.grammemes & EXCLUDED):
            return p
    return None


@lru_cache(None)
def forms(word):
    readings={}
    for p in noun(word).lexeme:
        key=norm(p.word)
        flag = DIRECT if p.tag.case=='nomn' else GEN if p.tag.case in ('gent','gen1','gen2') else OBLIQUE
        readings[key]=readings.get(key,0)|flag
    return readings


@lru_cache(None)
def product(query):
    for w in TOKEN.findall(norm(query)):
        if w in PREP:
            break
        if noun(w) is not None:
            return forms(w)
    return {}


def classify(paradigm, title):
    if not paradigm:
        return NONE
    tokens=TOKEN.findall(norm(title))
    result=NONE
    for i,w in enumerate(tokens):
        flag=paradigm.get(w,0)
        if not flag:
            continue
        # A preposition may be separated by up to two modifiers. Stop at
        # another potential noun to avoid attaching a distant preposition.
        preposition=competing=False
        for previous in tokens[max(0,i-3):i][::-1]:
            if previous in PREP:
                preposition=True
                break
            if previous.isnumeric():
                break
            if noun(previous) is not None:
                competing=True
                break
        if preposition and (flag & (OBLIQUE|GEN)):
            result=max(result,PREPOSITION)
        elif competing and (flag & GEN):
            result=max(result,POSSIBLE if (flag & DIRECT) else DEPENDENT)
        elif flag & DIRECT:
            return HEAD
    return result


def traits(part):
    path=OUT/f'{part}.npy'
    total=len(np.load(ROOT/f'cache/g_{part}.npy',mmap_mode='r'))
    arr=np.empty(total,np.uint8)
    p=0
    for batch in pd.read_csv(ROOT/f'data/{part}.csv.gz',usecols=['query','title'],
                             chunksize=100000,keep_default_na=False):
        n=len(batch)
        arr[p:p+n]=np.fromiter((classify(product(q),t) for q,t in zip(batch['query'],batch['title'])),np.uint8,count=n)
        p+=n
        if p%1_000_000==0:
            print(part,p,flush=True)
    assert p==total
    OUT.mkdir(exist_ok=True,parents=True)
    np.save(path,arr)
    print(part,np.bincount(arr,minlength=5),flush=True)


def changes(b,a,part='train'):
    role=np.load(OUT/f'{part}.npy',mmap_mode='r')[b.d.rows]
    other=np.repeat(np.logical_or.reduceat(role==HEAD,b.starts),b.sizes)
    strength=-.14*(other & ~(a[:,8]>0))
    primary=strength*((role==PREPOSITION)|(role==DEPENDENT))
    return dict(governed=primary,strict=strength*(role==PREPOSITION),
                ambiguous=primary+.5*strength*(role==POSSIBLE))


def coverage(b,edit):
    return {k:dict(rows=int((x!=0).sum()),queries=int(np.logical_or.reduceat(x!=0,b.starts).sum()))
            for k,x in edit.items()}


class Trial:
    def __init__(self):
        self.log=[]

    def __call__(self,b,a,base,v):
        from v114.ablate import decompose, write
        from v112.verify import actions
        anchors,_=decompose(b,a,base,v)
        edit=changes(b,a)
        write(OUT/f'coverage_{b.d.name}.json',coverage(b,edit))
        z=anchors['v109']
        scores={k:z+x for k,x in edit.items()}
        self.log.extend(actions(b,dict(v109=z,**scores)))
        return anchors | scores


def test_coverage():
    from evaluate import group_starts
    from v114.ablate import write
    def col(k):
        return np.load(ROOT/f'cache/{k}_test.npy',mmap_mode='r')
    g,d,a=map(col,['g','day','X'])
    totals={}
    for day in np.unique(d):
        ix=np.flatnonzero(d==day)
        starts=group_starts(g[ix])
        b=SimpleNamespace(d=SimpleNamespace(rows=ix),starts=starts,sizes=np.diff(np.r_[starts,len(ix)]))
        totals[str(day)]=coverage(b,changes(b,a[ix],'test'))
    write(OUT/'coverage_test.json',totals)


def check():
    for q,t,code in [('топливный бак','Крышка топливного бака',DEPENDENT),
                     ('топливный бак','Бак топливный',HEAD),
                     ('велосипед','Насос для горного велосипеда',PREPOSITION),
                     ('лодка','Мотор лодки',POSSIBLE),
                     ('продам велосипед','Куплю колесо',NONE),
                     ('велосипед','Велосипед и насос для велосипеда',HEAD),
                     ('чехол для телефона','Чехол для телефона',HEAD)]:
        assert classify(product(q),t)==code,(q,t,code,classify(product(q),t))


if __name__=='__main__':
    check()
    for part in ['train','test']:
        traits(part)
    from v114.ablate import run,against
    test_coverage()
    fn=Trial()
    run('v134/grammar.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    pd.DataFrame(fn.log).to_csv(OUT/'actions.csv',index=False)
