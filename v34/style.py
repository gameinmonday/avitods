"""Typed garment and footwear sizes in Russian marketplace queries and titles."""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import numpy as np
import pandas as pd

from v19.bench import ROOT, write
from v33.exposure import run

OUT=ROOT/"results_v34/style"
SPEC={
    "primary":"style", "categories":[5,27,29], "prior":"Earlier filters compared generic number relevance, product attributes and explicit gender. This experiment parses the typed size and nearby alternatives/intervals.",
    "inputs":"Current query, title, search category only. No actions, prices, inferred gender of the buyer, past or future impressions.",
    "size":"Compare requested and stated size in shared units. Alternative lists retain stated sizes. Short explicit dash intervals include intermediate conventional sizes. Size overlap +.30; gap of one step -.16, bigger gap -.45. Child height one-size larger -.10 vs one-size smaller -.21. Unknown=0.",
    "gender":"Both sides explicitly state a unique garment gender: +.055 if equal, -.21 on conflict. A unisex, missing or multi-gender description passes.",
    "system":"Compare default local, RU, EU, UK and US only within matching systems, except RU with unmarked local sizes. No cross-system conversions, no age-height mapping. Ignore ambiguous multi-system listings. Same adult/cat inference and recognized product family required for ambiguous numbers.",
    "controls":"literal = untyped numeric identity +.30/-.45 when both mention plausible numbers; sizes = all size rules alone; gender = explicit apparel gender alone. All fixed before scoring.",
    "gate":"Positive pooled early, D3 and D4, 3 or more D3 folds and positive V11 pooled/late.",
}

CATS=(5,27,29)
SHOE=re.compile(r"\b(?:ботин|полуботин|ботильон|сапог|полусапог|полусапож|сапож|кроссо[вф]|кросс[ыа]|кед[а-я]*(?!р)|туфл|обув|босонож|сандал|лофер|дутик|вален|мокасин|балетк|унты|сланц|чешк|пинетк|тапоч|тапк|сникер)")
CLOTH=re.compile(r"\b(?:куртк|курточ|костюм|комбин|комбен|полукомбин|пухов|пальто|полупальто|шуб[а-я]*|дублен|дублён|плать|плат[ьи]|джинс|брюк|штан|юбк|блуз|рубаш|боди|слип|кофт|свитш|свитер|джемпер|пуловер|футбол|толстов|худи|лонгсл|шорт|шапк|жилет|пиджак|блейз|блайз|парк[аи]|кокон|одежд|вещи|кимоно|купаль|колгот|ветров|олимпийк|тулуп|косух|дождев|топик|пижам|лосин|леггин|комплект|плавк|поло|пончо|сарафан)")
GENDER=(re.compile(r"\b(?:женск|женщин|девоч|девуш|девич|девч|women\b|girls?\b|female\b)"),re.compile(r"\b(?:мужск|мужчи|мальчи|юнош|пацан|mens?\b|boys?\b|male\b)"))
ALPHA={"xxxs":0,"xxs":1,"xs":2,"s":3,"m":4,"l":5,"xl":6,"xxl":7,"2xl":7,"xxxl":8,"3xl":8,"4xl":9,"5xl":10}
ALNUM=re.compile(r"(?<![\w])(?:xxxs|xxs|xs|[sml]|[2-5]xl|xxx[l]|xxl|xl)(?![\w])")
# Use literal Unicode lookalikes only in multi-character sizes. One Cyrillic м/с is usually a unit or preposition.
LOOK=str.maketrans("хХ","xx")
NUM=re.compile(r"(?<![\w])\d{1,3}(?:[.,]5)?(?![0-9])")
SIZE_HINT=re.compile(r"\b(?:размер[а-я]*|р-р|size|рост[а-я]*)\b")
HEIGHT_HINT=re.compile(r"\bрост(?:а|овка)?\b")
SYS=re.compile(r"(?<![a-zа-я])(?:eur|eu|rus|ru|us|uk)(?![a-zа-я])")
NON_SIZE=re.compile(r"^\s*(?:₽|руб|см\b|cm\b|мм\b|mm\b|лет\b|год[а-я]*\b|мес[а-я]*\b|кг\b|грам|%|дней|процент)")
DASH=re.compile(r"\s*(?:-|–|—|до)\s*")
AGE=re.compile(r"(?<!\w)(\d{1,2})\s*(месяц[а-я]*|мес\.?|лет|год[а-я]*)(?!\w)")
CHILD_HEIGHT=set(range(50,183,6))
SYSTEM_MAP={"eur":"eu","rus":"ru"}
KINDS=["height","local_shoe","local_garment","alpha","age","eu_shoe","us_shoe","uk_shoe","eu_garment","us_garment","uk_garment"]
STEP={"height":6,"local_shoe":1,"local_garment":2,"alpha":1,"age":12,"eu_shoe":1,"us_shoe":1,"uk_shoe":1,"eu_garment":2,"us_garment":2,"uk_garment":2}
MAXSPAN={"height":24,"alpha":3,"age":24,"shoe":4,"garment":8}

@dataclass(frozen=True)
class Parsed:
    product:str
    sex:int
    sizing:dict
    numbers:frozenset

def norm(value):
    return value.casefold().replace("ё","е").translate(LOOK)

@lru_cache(maxsize=160000)
def parse(value,cat):
    s=norm(value)
    shoe=bool(SHOE.search(s));cloth=bool(CLOTH.search(s))
    product="shoe" if shoe and not cloth else "garment" if cloth and not shoe else ""
    # Keep the ambiguity explicit if this describes a mixed lot.
    if shoe and cloth:product="mixed"
    male,female=bool(GENDER[1].search(s)),bool(GENDER[0].search(s))
    sex=0 if male==female or "унисекс" in s or "unisex" in s else (1 if male else -1)
    systems={SYSTEM_MAP.get(x,x) for x in SYS.findall(s)}
    system=next(iter(systems)) if len(systems)==1 else "local" if not systems else "ambiguous"
    system="local" if system=="ru" else system
    hint=bool(SIZE_HINT.search(s)); height=bool(HEIGHT_HINT.search(s))
    spans={}; literals=set()
    def add(key,x,st,end):spans.setdefault(key,[]).append((st,end,x))
    for m in ALNUM.finditer(s):
        # Standalone single letters preceding names often denote a brand.
        if len(m[0])==1 and m.end()!=len(s) and not hint and not product:continue
        add("alpha",ALPHA[m[0]],m.start(),m.end())
    for m in AGE.finditer(s):
        n=int(m[1]); months=m[2].startswith("мес")
        if cat==29 and 0<n<=(36 if months else 16):add("age",n if months else n*12,m.start(),m.end())
    for m in NUM.finditer(s):
        n=float(m[0].replace(",","."))
        if 15<=n<=182:literals.add(n)
        tail=s[m.end():]
        if tail and tail[0].isalpha() and not re.match(r"^(?:р(?:азмер)?\b|eu\b|uk\b|us\b|ru\b|см\b)",tail):continue
        if NON_SIZE.match(tail):
            if not ((cat==29 or height) and height and re.match(r"^\s*(?:см|cm)\b",tail)):continue
        if product=="mixed" or system=="ambiguous":continue
        if cat==29 and product!="shoe" and (n in CHILD_HEIGHT or (height and n.is_integer() and 50<=n<=182)):
            add("height",n,m.start(),m.end());continue
        if not shoe and n>=80 and n in CHILD_HEIGHT and height:
            add("height",n,m.start(),m.end());continue
        for p in (["shoe","garment"] if not product else [product]):
            if p=="shoe":
                valid=1<=n<=18 if system in ("us","uk") else (16 if cat==29 else 30)<=n<=50
            elif p=="garment":
                valid=(0<=n<=32 if system in ("us","uk") else (32<=n<=72 and n%2==0)) and cat!=29
            else:continue
            if valid:add(system+"_"+p,n,m.start(),m.end())
    sizes={}
    for typ,items in spans.items():
        values={e[2] for e in items}
        step=STEP[typ]
        maxspan=MAXSPAN[typ.split("_")[-1]]
        for (_,end,left),(st,_,right) in zip(items,items[1:]):
            if 0<right-left<=maxspan and DASH.fullmatch(s[end:st]):
                values.update(np.arange(left+step,right,step).tolist())
        if len(values)<=25:sizes[typ]=frozenset(values)
    return Parsed(product,sex,sizes,frozenset(literals))

def measure(q,t):
    if q.product=="mixed" or t.product=="mixed" or (q.product and t.product and q.product!=t.product):
        return 0.,0.,0,-1
    sex=0. if not q.sex or not t.sex else .055 if q.sex==t.sex else -.21
    shared=q.sizing.keys()&t.sizing.keys()
    # A pair of unqualified numbers alone cannot tell footwear from garment sizes.
    if not q.product and not t.product:
        shared=[k for k in shared if k in ("alpha","height","age")]
    evidence=[]
    for typ in sorted(shared):
        qv,tv=q.sizing[typ],t.sizing[typ]
        if qv&tv:
            val=.30
        else:
            gap=min(abs(x-y) for x in qv for y in tv)
            if gap<=STEP[typ]:
                val=-.10 if typ=="height" and min(tv)>max(qv) else -.21 if typ=="height" else -.16
            else:val=-.45
        evidence.append((val,typ))
    if not evidence:return 0.,sex,0,-1
    vals=[v for v,_ in evidence]
    # A conflicting label on one scale cannot veto confirmation on another one.
    if min(vals)<0<max(vals):return 0.,sex,0,-1
    val=float(np.mean(vals));return val,sex,1 if val>0 else -1,KINDS.index(evidence[0][1])

def fixtures():
    def f(q,t,c,expected):
        val=measure(parse(q,c),parse(t,c))[0]
        np.testing.assert_allclose(val,expected,rtol=0,atol=1e-10,err_msg=f"{q} / {t}")
    f("пуховик 48 50","Куртка 46–52",27,.30)
    f("сапоги 37,5","Ботинки 38",27,-.16)
    f("костюм на рост 116","праздничный костюм на мальчика 122",29,-.10)
    f("куртка рост 116","куртка 110",29,-.21)
    f("обувь EU 39","Обувь US 7",27,0)
    f("пуховик размера L","Куртка M–XL",27,.30)
    f("кроссовки nike air max 90","Кроссовки 95",27,0)
    f("комбинезон на 24 месяца","комбинезон на 2 года",29,.30)
    f("платье рост 128","Кроссовки 128",29,0)
    assert measure(parse("куртка женская",27),parse("мужская куртка",27))[1]==-.21

def build(part):
    OUT.mkdir(parents=True,exist_ok=True);fixtures()
    dst=OUT/f"evidence_{part}.npy";temp=dst.with_suffix(".partial.npy")
    catarr=np.load(ROOT/f"cache/X_{part}.npy",mmap_mode="r")[:,3]
    out=np.lib.format.open_memmap(temp,mode="w+",dtype=np.float32,shape=(len(catarr),6))
    at=0
    for batch in pd.read_csv(ROOT/f"data/{part}.csv.gz",usecols=["category","title","query"],keep_default_na=False,chunksize=90000):
        n=len(batch);cat=batch.category.to_numpy();np.testing.assert_array_equal(cat,catarr[at:at+n])
        z=np.zeros((n,6),dtype=np.float32);z[:,4]=-1
        titles=batch.title.to_numpy();queries=batch["query"].to_numpy()
        for i in np.flatnonzero(np.isin(cat,CATS)):
            q=parse(queries[i],cat[i])
            if not (q.sex or q.sizing or q.numbers):continue
            t=parse(titles[i],cat[i])
            size,sex,agree,typ=measure(q,t)
            literal=(.30 if q.numbers&t.numbers else -.45) if q.numbers and t.numbers else 0.
            z[i]=size,sex,literal,agree,typ,bool(q.sizing)
        out[at:at+n]=z;at+=n
    if at!=len(out):raise ValueError("Incomplete raw CSV")
    out.flush();del out;temp.replace(dst)

def variants(b,a,base):
    part="test" if b.d.name=="test" else "train"
    path=OUT/f"evidence_{part}.npy"
    if not path.exists():build(part)
    v=np.load(path,mmap_mode="r")[b.d.rows]
    if part=="train":
        by={}
        for k,mask in {"query_with_size":v[:,5]>0,"titles_in_scope":np.isin(a[:,3],CATS),"size_match":v[:,3]>0,"size_conflict":v[:,3]<0,
                       "gender_comparable":v[:,1]!=0,**{name:v[:,4]==i for i,name in enumerate(KINDS)}}.items():
            by[k]=dict(rows=int(mask.sum()),queries=int(np.maximum.reduceat(mask,b.starts).sum()))
        write(OUT/f"coverage{b.d.name}.json",by)
    return {"style":v[:,0]+v[:,1],"sizes":v[:,0],"gender":v[:,1],"literal":v[:,2]}

if __name__=="__main__":
    run("v34/style.py",SPEC,variants,OUT)
    res=json.loads((OUT/"against_v30.json").read_text())["style"]
    passed=(res["early"]["vs_v30"]["mean"]>0 and min(res["days"][i]["vs_v30"]["mean"] for i in ("3","4"))>0 and res["fold_wins"]>=3 and min(res[x]["weighted_vs_v30"]["mean"] for x in ("all","late"))>0)
    write(OUT/"decision.json",dict(qualified=passed))
