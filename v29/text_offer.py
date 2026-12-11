"""Calibrate explicit terms of sale in Russian titles, relative to the frozen V27 score."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from v19.bench import array, digest, frame, reference, write
from v23.contrast import pairs
from v28.common import Boundary, ROOT, compare28, restore

OUT = ROOT / "results_v29/text"
# Only phrases expressing terms of sale or condition of the particular item.
# Common words like «магазин», «новая», «доставка» also name goods and places.
PHRASES = {
    "catalog": (r"в ассортименте|широкий ассортимент|в наличии|под заказ|на заказ|"
                r"разн(?:ые|ых) (?:цвет[а-я]*|модел[а-я]*|размер[а-я]*)|"
                r"все (?:размеры|цвета|модели)|на выбор|оптом|опт и розница|"
                r"от производителя|со склада|любые размеры|большой выбор"),
    "sales_terms": (r"в рассрочку|без переплат|с гарантией|гарантия\s+\d+|"
                    r"акция|скидк[аи]|распродажа|промокод[а-я]*|доставка по (?:рф|россии)|"
                    r"с доставкой|под ключ|с установкой|трейд[ -]?ин|trade[ -]?in"),
    "quote": (r"договорная цена|цена договорная|цен[ау] (?:уточняйте|уточним|по запросу|в лс)|"
              r"уточняйте цен[уы]|от \d[\d ,.]{0,8}\s?(?:руб[а-я]*|₽)|"
              r"цен[аы] от|за (?:погонный метр|пог\.? метр|квадратный метр)|"
              r"\d+\s?(?:руб[а-я]*|₽)\s?[/з]\s?(?:м2|м²|метр)"),
    "personal": (r"продам|продаю|продадим|отдам|торг уместен|небольшой торг|"
                 r"из личной коллекции|из личного гардероба|в одних руках|"
                 r"со своей машины|одевал[аи]?|носил[аи]?|не подош[её]л[аи]?|"
                 r"один раз|пару раз|без носки|не ношен[а-я]*|нов[а-я]* с бирк[а-я]*"),
    "condition": (r"б[ /.-]+у|бу|в (?:отличном|идеальном|хорошем|рабочем|новом) состоянии|"
                  r"состояние (?:отличное|идеальное|хорошее|нового)|как нов[а-я]*|"
                  r"без (?:следов (?:носки|эксплуатации)|дефектов|пробега|ремонта)"),
    "defect": (r"на (?:запчасти|разбор|восстановление)|под восстановление|не включается|"
               r"не работает|нерабочи[а-я]*|с дефектом|разбит[а-я]*|требует ремонта|"
               r"после (?:дтп|аварии)|нет комплекта"),
}
NAMES = [*PHRASES, "symbolic_price", "discounted_catalog"]
BITS = {n: i for i, n in enumerate(PHRASES)}
RX = re.compile(r"(?<!\w)(?:" + "|".join(f"(?P<{k}>{v})" for k,v in PHRASES.items()) + r")(?!\w)")
PRIOR = np.array([-.060, -.035, -.090, .045, .025, -.070, -.140, -.065])
CONFIG = {
    "base": "V27",
    "design": "Sparse terms-of-sale residual. Title cues requested by same query pass without correction. Fit only previous mature devices-independent outcomes, no category/seller or listing ID target encoding.",
    "fields": NAMES, "feature_pattern": PHRASES,
    "prior_score_correction": PRIOR.tolist(),
    "maturity": {"0": [], "1": [], "2": [0], "3": [0,1], "4": [0,1,2], "test":[0,1,2,3,4]},
    "calibration": "V23 exhaustive unequal-target pairs inside baseline top16; weights gain / IDCG * exp(-gap/.65). Fixed logit prior on gap=.75. L2=70 per score coefficient, pool all mature pairs with unequal fields. Half posterior update; clip total score offset to ±.25.",
    "validation": "Single candidate. Require positive early and late, both day3 and day4, >=3/5 day3 folds, positive shifted late and pooled before production.",
}

@lru_cache(maxsize=160000)
def tags(text):
    text=text.casefold().replace("ё","е")
    value=0
    for match in RX.finditer(text):
        value |= 1 << BITS[match.lastgroup]
    return value

def prepare(part):
    path=OUT/f"fields_{part}.npy"
    fields=[]
    row=0
    source=np.load(ROOT/f"cache/X_{part}.npy",mmap_mode="r")
    for batch in pd.read_csv(ROOT/f"data/{part}.csv.gz",usecols=["title","query","price"],keep_default_na=False,chunksize=125000):
        # Input and price reference must address the exact same raw row.
        n=len(batch)
        np.testing.assert_array_equal(batch.price.to_numpy(dtype=np.float32), source[row:row+n,1])
        title_codes,tu=pd.factorize(batch.title,sort=False)
        query_codes,qu=pd.factorize(batch["query"],sort=False)
        t=np.fromiter((tags(x) for x in tu),dtype=np.uint8,count=len(tu))[title_codes]
        q=np.fromiter((tags(x) for x in qu),dtype=np.uint8,count=len(qu))[query_codes]
        fields.append(t&(~q))
        row+=n
    if row!=len(source): raise ValueError("Unexpected raw row count")
    out=np.concatenate(fields)
    temp=path.with_suffix(".tmp.npy")
    np.save(temp,out);temp.replace(path)
    return out

def design(flags, raw):
    lexical=[(flags & (1<<i))!=0 for i in range(len(BITS))]
    price=raw[:,1]
    # The feature store has the median of the current search in log1p units.
    rel=raw[:,25]
    symbolic=(price<=10)|np.isin(price,[11,22,33,44,55,66,77,88,99,100,111,222,333,444,555,666,777,888,999,1111,1234,12345])
    symbolic &= (rel< -np.log(12)) & (raw[:,15]>=5)
    catalog=lexical[BITS["catalog"]]|lexical[BITS["quote"]]
    return np.stack([*lexical,symbolic,catalog&(rel< -np.log(3))],axis=1).astype(np.float32)

def fit(hist):
    if not hist:
        return PRIOR.copy()
    z,y,w=[np.concatenate(rows) for rows in zip(*hist)]
    x=z[:,1:];gap=z[:,0]
    def loss(beta):
        logit=.75*(gap+x@beta)
        drift=beta-PRIOR
        return (np.sum(w*(np.logaddexp(0.,logit)-y*logit))+35.*(drift@drift),
                .75*x.T@(w*(expit(logit)-y))+70.*drift)
    ans=minimize(loss,PRIOR,jac=True,method="L-BFGS-B")
    if not ans.success:raise RuntimeError(ans.message)
    return PRIOR+.5*(ans.x-PRIOR)

def evaluate():
    spec={**CONFIG, "code_sha256":digest(Path(__file__))}
    if (OUT/"choice.json").is_file() and json.loads((OUT/"choice.json").read_text())!=spec:
        raise ValueError("Fixed design changed")
    write(OUT/"choice.json",spec)
    flags=prepare("train")
    ref=reference()
    parts=[];hist=[];coefs={}
    for day in range(5):
        b=Boundary(day,labels=True)
        base,*_=restore(b)
        x=design(flags[b.d.rows],array(b))
        beta=fit([hist[i] for i in CONFIG["maturity"][str(day)]])
        if day<3:
            z,y,w=pairs(b,base,x)
            informative=np.any(z[:,1:]!=0,axis=1)
            hist.append((z[informative],y[informative],w[informative]))
        pred=base+np.clip(x@beta,-.25,.25)
        coefs[str(day)]={"beta":dict(zip(NAMES,beta.tolist())),"rows_with_flags":dict(zip(NAMES,x.sum(axis=0).astype(int).tolist()))}
        parts.append(frame(b,{"v27":base,"text_offer":pred},ref))
        print(day, (parts[-1].text_offer-parts[-1].v27).mean(),flush=True)
    write(OUT/"coefficients.json",coefs)
    compare28(pd.concat(parts,ignore_index=True),["text_offer"],OUT)
    r=json.loads((OUT/"against_v27.json").read_text())["text_offer"]
    ok=all(r["days"][str(i)]["vs_v27"]["mean"]>0 for i in [3,4]) and all(r[k]["vs_v27"]["mean"]>0 for k in ["early","late"]) and r["fold_wins"]>=3 and all(r[k]["weighted_vs_v27"]["mean"]>0 for k in ["late","all"])
    write(OUT/"gate.json",{"qualified_for_test":ok})

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("command",choices=["evaluate"]);parser.parse_args()
    assert tags("Куртка под заказ")&(1<<BITS["catalog"])
    assert not tags("Магазин для шурупов")
    assert tags("Мой телефон на запчасти")&(1<<BITS["defect"])
    evaluate()
