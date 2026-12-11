"""Use terms introduced by a recent search reformulation to modify the current V21 repeat penalty."""
import argparse
from functools import lru_cache
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import pandas as pd
import pymorphy3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta
from v9.history_shift import keys
from v15.metric_boundary import Boundary
from v19.bench import ratio, write
from v20.recent import previous
from v21.fatigue import variants as original_scores

OUT = ROOT / "results_v22/semantic"
MORPH = pymorphy3.MorphAnalyzer()
TOKEN = re.compile(r"[а-яa-z]+|\d+(?:[.,]\d+)?")
STOP = set("и в на для по с под за у к до от при из без между что как это есть или же только купить куплю бу б быть товар объявление авито продажа продать".split())
ALIAS = dict(айфон="iphone", айпад="ipad", самсунг="samsung", сяоми="xiaomi", редми="redmi",
             хуавей="huawei", хонор="honor", бмв="bmw", мерседес="mercedes", тойота="toyota",
             лада="lada", рено="renault", киа="kia", ниссан="nissan", мазда="mazda",
             ксиоми="xiaomi", макс="max", лайт="lite", гб="gb", тб="tb")
SPEC = {
    "baseline":"V21 selective. Additional input uses only the present listing title, the current query, and the query linked by v20.recent.previous. No behavior labels or prior query ranking scores enter the new feature.",
    "predecessor":"Require V20-valid strictly lower age for same day/item in (0,3600)s, matching known views; exclude tied previous age buckets; require same category. User identity is unobserved.",
    "reformulation":"Lowercase and ё→е. Russian dictionary lemmas, normalized model numbers and unchanged English words. Remove function words. At least one shared alphabetic term and one new term. Require shared term to appear in present title.",
    "adjustment":"Multiply current V21 repeat penalty by 0.45 if all added words appear in the title, 1.22 if none appear, otherwise 1.0.",
    "gate":"Freeze one formula prior to any evaluation; positive pooled D0–2, positive D3 and at least three winning D3 folds, positive D4 and positive V11-weighted D3–4.",
}


@lru_cache(maxsize=90000)
def lemma(word):
    if word in ALIAS:
        return ALIAS[word]
    if word[0].isdigit():
        return word.replace(",", ".")
    if len(word)<2 or word in STOP:
        return ""
    if not ("а" <= word[0] <= "я"):
        return word
    result = MORPH.parse(word)[0].normal_form
    return ALIAS.get(result, result)


@lru_cache(maxsize=90000)
def words(text):
    text = text.casefold().replace("ё","е")
    return frozenset(t for w in TOKEN.findall(text) if (t:=lemma(w)) and t not in STOP)


@lru_cache(maxsize=80000)
def changes(old_query, new_query):
    if old_query == new_query:
        return None
    old, new = words(old_query), words(new_query)
    added = new-old
    shared = {t for t in old&new if t[0].isalpha() and len(t)>=2}
    return (shared, added) if shared and added else None


def classify(change, title):
    if change is None:
        return 0
    shared, added = change
    present = words(title)
    if shared.isdisjoint(present):
        return 0
    if added <= present:
        return 1
    return -1 if added.isdisjoint(present) else 0


def frozen():
    OUT.mkdir(exist_ok=True, parents=True)
    spec = {**SPEC, "sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "pymorphy3":pymorphy3.__version__, "russian_dictionary":MORPH.dictionary.meta["source_revision"]}
    target=OUT/"choice.json"
    if target.exists() and json.loads(target.read_text()) != spec:
        raise ValueError("Frozen experiment recipe mismatch")
    if not target.exists():
        write(target, spec)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def clock_links(part, group):
    days = np.load(ROOT/f"cache/day_{part}.npy", mmap_mode="r")
    tab = np.load(ROOT/f"cache/X_{part}.npy", mmap_mode="r")
    item = keys(part)
    source = np.full(len(days), -1, dtype=np.int32)
    for day in np.unique(days):
        rows = np.flatnonzero(days == day)
        b = SimpleNamespace(d=SimpleNamespace(name=("test" if part=="test" else str(day)), rows=rows, group=group[rows]))
        a = tab[rows]
        prev, valid, dt = previous(b, a)
        age, iid = a[:,2], item[rows]
        order = np.lexsort((age,iid))
        tied = np.zeros(len(rows), dtype=bool)
        adjacent = (iid[order[1:]] == iid[order[:-1]]) & (age[order[1:]] == age[order[:-1]])
        tied[order[1:][adjacent]] = True
        tied[order[:-1][adjacent]] = True
        take = valid & ~tied[prev] & (a[:,3] == a[prev,3])
        selected = np.flatnonzero(take)
        if not ((age[prev[selected]] < age[selected]).all() and (dt[selected]<3600).all()
                and (iid[prev[selected]]==iid[selected]).all()):
            raise ValueError("Invalid source timestamp or item")
        source[rows[selected]] = b.d.group[prev[selected]]
    return source


def raw_flags(part):
    dest = OUT/f"change_{part}.npy"
    if dest.exists():
        return np.load(dest, mmap_mode="r")
    g = np.load(ROOT/f"cache/g_{part}.npy", mmap_mode="r")
    starts = group_starts(g)
    np.testing.assert_array_equal(g[starts], np.arange(len(starts)))
    source = clock_links(part,g)
    use = np.flatnonzero(source>=0)
    queries = np.empty(len(starts), dtype=object)
    titles = np.empty(len(use), dtype=object)
    offset = 0
    for batch in pd.read_csv(ROOT/f"data/{part}.csv.gz", usecols=["query","title"], chunksize=120000,
                             keep_default_na=False, dtype=str):
        end = offset+len(batch)
        first,last = np.searchsorted(starts,[offset,end])
        queries[first:last] = batch["query"].to_numpy()[starts[first:last]-offset]
        a,b = np.searchsorted(use,[offset,end])
        titles[a:b] = batch.title.to_numpy()[use[a:b]-offset]
        offset=end
    if offset != len(g):
        raise ValueError("Text and group rows misaligned")
    flags = np.zeros(len(g), dtype=np.int8)
    for j,row in enumerate(use):
        delta=changes(queries[source[row]], queries[g[row]])
        flags[row] = classify(delta,titles[j])
    tmp = OUT/f"change_{part}.partial.npy"
    np.save(tmp,flags)
    tmp.replace(dest)
    return flags


def adjust(v15,v21,flags):
    penalty=v21-v15
    if np.max(penalty)>2e-14:
        raise ValueError("Expected the archived V21 nonpositive repeat correction")
    return v21 + np.where(flags==1,-.55,np.where(flags==-1,.22,0.))*penalty


def summary(frame):
    delta=frame.candidate-frame.v21
    w=np.clip(frame.pooled_odds.to_numpy(),.2,5.)
    return {"n":len(frame), "candidate":float(frame.candidate.mean()), "v21":float(frame.v21.mean()),
            "vs_v21":paired_delta(frame.candidate,frame.v21),
            "weighted_candidate":float(np.average(frame.candidate,weights=w)), "weighted_vs_v21":ratio(delta,w),
            "up":int((delta>1e-14).sum()), "down":int((delta< -1e-14).sum())}


def score_day(day,flags,reference):
    b=Boundary(day,labels=True)
    base=b.predict(.25)[0]
    original=original_scores(b,base)["selective"]
    score=adjust(base,original,flags[b.d.rows])
    metric=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    keep=metric.ideal>0
    frame=reference[reference.day==day].set_index("query_index").loc[metric.group_ids[keep]].reset_index()
    np.testing.assert_allclose(frame.v21,metric.per_query(original)[keep],atol=2e-15,rtol=0)
    frame["candidate"]=metric.per_query(score)[keep]
    frame["changed_rows"]=np.add.reduceat(score!=original,b.starts,dtype=np.int64)[keep]
    if ((np.abs(frame.candidate-frame.v21)>1e-14)&(frame.changed_rows==0)).any():
        raise ValueError("Changed a query outside repeat adjustments")
    return frame


def evaluate():
    digest=frozen()
    flags=raw_flags("train")
    input_path=ROOT/"results_v21/fatigue/per_query.csv.gz"
    baseline=pd.read_csv(input_path,usecols=["day","query_index","fold","selective","pooled_odds"],
                         float_precision="round_trip").rename(columns={"selective":"v21"})
    frames=[score_day(d,flags,baseline) for d in (0,1,2)]
    early=summary(pd.concat(frames))
    write(OUT/"early.json",{"recipe_sha":digest,"early":early})
    d3=score_day(3,flags,baseline)
    folds={str(k):summary(df) for k,df in d3.groupby("fold")}
    wins=sum(r["vs_v21"]["mean"]>0 for r in folds.values())
    d3_pass=early["vs_v21"]["mean"]>0 and summary(d3)["vs_v21"]["mean"]>0 and wins>=3
    write(OUT/"confirmation.json",{"recipe_sha":digest,"passed":d3_pass,"wins":wins,"folds":folds})
    frames.extend([d3,score_day(4,flags,baseline)])
    pooled=pd.concat(frames,ignore_index=True)
    pooled.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    result={"choice_sha":digest,"days":{str(i):summary(f) for i,f in enumerate(frames)},
            "all":summary(pooled),"early":early,"late":summary(pooled[pooled.day>=3]),"fold3_wins":wins,
            "positive_impressions":int((flags>0).sum()),"negative_impressions":int((flags<0).sum()),
            "changed_eligible_queries":int((pooled.changed_rows>0).sum())}
    result["passed"]=bool(d3_pass and result["days"]["4"]["vs_v21"]["mean"]>0 and result["late"]["weighted_vs_v21"]["mean"]>0)
    write(OUT/"report.json",result)
    print(result["all"], result["late"],result["passed"],flush=True)


def test():
    frozen()
    flags=raw_flags("test")
    v15=np.load(ROOT/"results_v15/metric/scores_test.npy",mmap_mode="r")
    v21=np.load(ROOT/"results_v21/fatigue/selective/scores.npy",mmap_mode="r")
    score=adjust(v15,v21,flags)
    if score.shape!=flags.shape or not np.isfinite(score).all():
        raise ValueError("Incomplete test scores")
    np.save(OUT/"pred_test.npy",score)
    write(OUT/"test.json",{"rows":len(score),"changed":int((score!=v21).sum())})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","evaluate","test"))
    stage=cli.parse_args().stage
    if stage=="freeze":
        print(frozen())
    elif stage=="evaluate":
        evaluate()
    else:
        test()
