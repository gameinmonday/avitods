"""Check case government before interpreting a Russian noun as a compatibility reference."""
from functools import lru_cache
from types import SimpleNamespace
from v134.grammar import (ROOT,OUT as OLD,SPEC as OLD_SPEC,HEAD,PREPOSITION,PREP,
                          TOKEN,M,norm,noun,product,classify,coverage,changes as old_changes,np,pd)
from v138.cache import trial, OUT as CACHE, write, digest
from evaluate import group_starts

OUT=ROOT/'results_v140/preposition'
NAMES=['purpose','licensed','phrase']
LICENSE={
    'для':['gent'],'из':['gent'],'от':['gent'],'у':['gent'],'без':['gent'],'до':['gent'],
    'после':['gent'],'вместо':['gent'],'к':['datv'],'ко':['datv'],'по':['datv','accs','loct'],
    'под':['accs','ablt'],'на':['accs','loct'],'в':['accs','loct'],'во':['accs','loct'],
    'про':['accs'],'за':['accs','ablt'],'при':['loct'],'перед':['ablt'],'над':['ablt'],
    'с':['gent','accs','ablt'],'со':['gent','accs','ablt']}
PURPOSE={k:LICENSE[k] for k in ['для','к','ко','от','без','вместо']}
PURPOSE.update(на=['accs'],под=['accs'])
assert set(LICENSE)==PREP
SPEC=dict(primary='purpose',anchor='V109 veto',preprocessing=digest(ROOT/'v134/grammar.py'),
    lexicon=OLD_SPEC['lexicon'],licensed=LICENSE,purpose=PURPOSE,
    hypothesis='The Russian preposition must license the observed case, and an intended purpose is more informative than mere location or accompaniment.',
    rule='Filter V134 strict to plausible purpose, source or exclusion mentions with a licensed case. Keep its 0.14 penalty, direct competitor requirement and view guard.',
    controls='Licensed retains every V134 preposition with a matching case. Phrase further restricts purpose to a preceding nominative and agreement of all intervening words with one candidate noun reading.',
    gate='Positive early, D3 with at least three positive folds, D4, all, late and weighted all/late vs V109. Then review direct contacts, stress and temporal gap on reused days.')


def reading(tag):
    case={'gen1':'gent','gen2':'gent','loc1':'loct','loc2':'loct','acc2':'accs'}.get(tag.case,tag.case)
    return (case,tag.number,None if tag.number=='plur' else tag.gender)


@lru_cache(None)
def parse(query):
    for w in TOKEN.findall(norm(query)):
        if w in PREP: break
        p=noun(w)
        if p is None: continue
        result={}
        for entry in p.lexeme:
            result.setdefault(norm(entry.word),set()).add(reading(entry.tag))
        assert set(result)==set(product(query))
        return result
    return {}


@lru_cache(None)
def modifier(word):
    if not M.word_is_known(word): return set()
    return {reading(p.tag) for p in M.parse(word) if p.tag.POS in ('ADJF','PRTF')}


def code(query,title):
    # Nested sets: 1 licensed, 2 purpose, 3 purpose plus a complete local noun phrase.
    tokens=TOKEN.findall(norm(title));paradigm=parse(query)
    answer=0
    for i,w in enumerate(tokens):
        if w not in paradigm: continue
        for j in range(i-1,max(-1,i-4),-1):
            prep=tokens[j]
            if prep in PREP:
                compatible={r for r in paradigm[w] if r[0] in LICENSE[prep]}
                if compatible:
                    answer=max(answer,1)
                specific={r for r in compatible if r[0] in PURPOSE.get(prep,())}
                if specific:
                    answer=max(answer,2)
                    for adj in tokens[j+1:i]:
                        specific &= modifier(adj)
                    if specific and any(noun(x) is not None for x in tokens[max(0,j-3):j]):
                        return 3
                break
            if prep.isnumeric() or noun(prep) is not None: break
    return answer


def traits(part):
    old=np.load(OLD/f'{part}.npy',mmap_mode='r')
    values=np.zeros(len(old),np.uint8)
    start=0
    for frame in pd.read_csv(ROOT/f'data/{part}.csv.gz',usecols=['query','title'],
                             chunksize=100000,keep_default_na=False):
        pos=np.flatnonzero(old[start:start+len(frame)]==PREPOSITION)
        frame0=frame.iloc[pos]
        for i,q,t in zip(pos,frame0['query'],frame0['title']):
            assert classify(product(q),t)==PREPOSITION
            values[start+i]=code(q,t)
        start+=len(frame)
    assert start==len(old)
    OUT.mkdir(exist_ok=True,parents=True)
    np.save(OUT/f'{part}.npy',values)
    print(part,'prepositions in V134, broken down by level',np.bincount(values[old==PREPOSITION],minlength=4),flush=True)


def changes(b,a,part='train'):
    old=np.load(OLD/f'{part}.npy',mmap_mode='r')[b.d.rows]
    code_=np.load(OUT/f'{part}.npy',mmap_mode='r')[b.d.rows]
    direct=np.repeat(np.logical_or.reduceat(old==HEAD,b.starts),b.sizes)
    baseline=-.14*(direct & (old==PREPOSITION) & ~(a[:,8]>0))
    np.testing.assert_array_equal(baseline,old_changes(b,a,part)['strict'])
    return {k:baseline*(code_>=level) for k,level in zip(NAMES,[2,1,3])}


def variants(b,a,z):
    edits=changes(b,a)
    write(OUT/f'coverage_{b.d.name}.json',coverage(b,edits))
    return {k:z+d for k,d in edits.items()}


def test_coverage():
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
    for q,t,expected in [('велосипед','Педали для велосипеда',3),
                         ('велосипед','Педали для велосипед',0),
                         ('велосипед','Насос для горного велосипеда',3),
                         ('велосипед','Насос для горной велосипеда',2),
                         ('велосипед','Сумка на велосипеде',1),
                         ('велосипед','Для велосипеда',2),
                         ('велосипед','Рама от велосипеда',3),
                         ('чехол','Телефон с чехлом',1),
                         ('мотор','Бак под мотор',3)]:
        assert classify(product(q),t)==PREPOSITION
        assert code(q,t)==expected,(q,t,code(q,t),expected)


if __name__=='__main__':
    check()
    if not (CACHE/'manifest.json').is_file():
        raise RuntimeError('Prepare the frozen V138 scores first')
    for part in ('train','test'):
        traits(part)
    test_coverage()
    trial('v140/preposition.py',SPEC,OUT,variants,NAMES)
