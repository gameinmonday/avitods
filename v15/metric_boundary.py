"""One independently corroborated exchange at the NDCG cutoff, on the frozen V12 ranker."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results_v15/metric"
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta, blend_scores
from v8.data import load_split
from v9.fusion import tiny_scores
from v10.tiny_contacts import probabilities
from v12.text_margin import predict as text_margin

GRID=(.05,.12,.25)
EPS=1e-14


def write(name,obj):
    OUT.mkdir(exist_ok=True,parents=True)
    file=OUT/name
    temp=file.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    temp.replace(file)


def read(name):
    return json.loads((OUT/name).read_text())


def sha(name):
    return hashlib.sha256((OUT/name).read_bytes()).hexdigest()


class Boundary:
    def __init__(self,day,labels=False):
        self.d=d=load_split(day,labels=labels)
        probs=probabilities(d)
        tiny=tiny_scores(d)
        source="test" if str(day)=="test" else "train"
        raw=np.load(ROOT/f"results_v9/text/phrase_{source}.npy",mmap_mode="r")
        self.prepare(d.group,d.item,d.incumbent,d.raw,probs,tiny,raw[d.rows])

    def prepare(self,group,item,v3,ballots,probs,tiny,phrase):
        n=len(group)
        if ballots.shape!=(n,8) or probs.shape!=(n,3) or any(np.asarray(a).shape!=(n,) for a in (item,v3,tiny,phrase)):
            raise ValueError("Missing or misaligned candidate predictions")
        if not all(np.isfinite(a).all() for a in (v3,ballots,probs,tiny,phrase)):
            raise ValueError("Invalid candidate signal")
        self.starts=group_starts(group)
        self.sizes=np.diff(np.r_[self.starts,n])
        np.testing.assert_array_equal(probs[:,1]+3*probs[:,2],tiny)
        self.blend99=blend_scores(group,v3,tiny,.01)
        self.v12=text_margin(group,item,self.blend99,phrase)
        self.order=np.lexsort((item,-self.v12,group))
        sorted_score=self.v12[self.order]
        # Swapping unique score values never modifies the position of a third item under lexical ties.
        tied=np.zeros(len(sorted_score),dtype=bool)
        same=(np.diff(sorted_score)==0)&(np.diff(group[self.order])==0)
        tied[:-1]|=same
        tied[1:]|=same
        self.options=[]
        opened=probs[:,1]+probs[:,2]
        for offset in (10,11):
            qs=np.flatnonzero(self.sizes>offset)
            si=self.starts[qs]+9
            sj=self.starts[qs]+offset
            sb=self.order[si]
            sc=self.order[sj]
            votes=(ballots[sc]>ballots[sb]).sum(axis=1)
            gap=self.v12[sb]-self.v12[sc]
            ok=(~tied[si])&(~tied[sj])&(votes>=5)&(probs[sc,2]>probs[sb,2])&(opened[sc]>opened[sb])
            self.options.append((qs[ok],sb[ok],sc[ok],votes[ok],gap[ok]))

    def predict(self,gap_limit):
        best=np.full(len(self.starts),-1,dtype=np.int8)
        out=np.full((len(self.starts),2),-1,dtype=np.int64)
        for qs,b,c,v,gaps in self.options:
            take=(gaps<=gap_limit)&(v>best[qs])
            out[qs[take],0]=b[take]
            out[qs[take],1]=c[take]
            best[qs[take]]=v[take]
        changed=best>=0
        b,c=out[changed].T
        pred=self.v12.copy()
        pred[b],pred[c]=self.v12[c],self.v12[b]
        return pred,changed


def compare(day,grid):
    x=Boundary(day,labels=True)
    d=x.d
    m=PreparedNDCG(d.group,d.item,d.y)
    good=m.ideal>0
    base=m.per_query(x.v12)[good]
    benchmark=m.per_query(x.blend99)[good]
    ref=pd.read_csv(ROOT/"results_v12/text_margin/per_query.csv.gz",
                    usecols=["query_index","day","blend99","candidate"],float_precision="round_trip")
    ext=ref.loc[ref.day==day].set_index("query_index").loc[m.group_ids[good]]
    np.testing.assert_allclose(base,ext.candidate,rtol=0,atol=2e-15)
    np.testing.assert_allclose(benchmark,ext.blend99,rtol=0,atol=2e-15)
    frames={}
    folds=d.fold[m.starts][good]
    for cap in grid:
        scores,changes=x.predict(cap)
        new=m.per_query(scores)[good]
        frame=pd.DataFrame(dict(query_index=m.group_ids[good],day=day,fold=folds,candidate=new,v12=base,
                                blend99=benchmark,exchanged=changes[good]))
        # NDCG when changing just rank 10 has a known exact delta. Validate every query.
        if np.any((new!=base)&~changes[good]):
            raise ValueError("A query outside the requested exchanges changed")
        before=x.order[np.maximum(0,(x.starts+np.minimum(x.sizes,10)-1))]
        after=np.lexsort((d.item,-scores,d.group))[x.starts+np.minimum(x.sizes,10)-1]
        delta=(d.y[after[good]].astype(float)-d.y[before[good]].astype(float))*m.discount[9]/m.ideal[good]
        np.testing.assert_allclose(new-base,delta,rtol=0,atol=4e-16)
        frames[cap]=(frame,int(changes.sum()))
    return frames


def summarize(frame,changed_all=None):
    s=dict(n=len(frame),ndcg=float(frame.candidate.mean()),v12=float(frame.v12.mean()),blend99=float(frame.blend99.mean()),
           vs_v12=paired_delta(frame.candidate,frame.v12),vs_blend99=paired_delta(frame.candidate,frame.blend99),
           exchanged_eligible=int(frame.exchanged.sum()),sum_query_wins=int((frame.candidate>frame.v12+EPS).sum()),
           sum_query_losses=int((frame.candidate<frame.v12-EPS).sum()))
    if changed_all is not None: s["exchanged_all"]=int(changed_all)
    return s


def early():
    design=dict(caps=list(GRID),anchor="V12 text margin",positions=[10,11,12],votes_required=5,component_count=8,
                independent_tiny_requirements=["P1+P3 higher","P3 higher"],
                priority=["highest votes","earliest original position"],early_days=[0,1,2],confirmation_day=3,
                acceptance="positive pooled D0–2 and at least 2/3 winning days vs V12; positive D3 vs V12 and 99/1 and at least 3/5 winning D3 folds vs V12",
                tie_rule="smaller numerical gap cap preferred", scope="retrospective repeated holdouts")
    write("design.json",design)
    estimated={day:compare(day,GRID) for day in (0,1,2)}
    trials=[]
    for cap in GRID:
        parts={d:t[cap] for d,t in estimated.items()}
        frame=pd.concat([p for p,n in parts.values()],ignore_index=True)
        s=summarize(frame,sum(n for p,n in parts.values()))
        days={str(d):summarize(p,n) for d,(p,n) in parts.items()}
        win=sum(v["vs_v12"]["mean"]>EPS for v in days.values())
        trials.append(dict(gap_cap=cap,stats=s,days=days,day_wins=win,passed=s["vs_v12"]["mean"]>EPS and win>=2))
        frame.to_csv(OUT/f"early_{cap:g}.csv.gz",index=False,float_format="%.17g")
    valid=[r for r in trials if r["passed"]]
    pool=valid or trials
    best=max(r["stats"]["vs_v12"]["mean"] for r in pool)
    selected=next(r for r in pool if best-r["stats"]["vs_v12"]["mean"]<=EPS)
    out=dict(cap=selected["gap_cap"],passed=bool(valid),trials=trials,design_sha256=sha("design.json"))
    write("early.json",out)
    print("early",[(t["gap_cap"],t["day_wins"],t["stats"]["vs_v12"]["mean"]) for t in trials],out["cap"],out["passed"],flush=True)


def confirm():
    early_result=read("early.json")
    cap=early_result["cap"]
    frame,changed=compare(3,[cap])[cap]
    stats=summarize(frame,changed)
    by_fold={str(k):summarize(df) for k,df in frame.groupby("fold")}
    if len(by_fold)!=5: raise ValueError("Incomplete D3 folds")
    win=sum(p["vs_v12"]["mean"]>EPS for p in by_fold.values())
    passed=early_result["passed"] and stats["vs_v12"]["mean"]>EPS and stats["vs_blend99"]["mean"]>EPS and win>=3
    frame.to_csv(OUT/"day3.csv.gz",index=False,float_format="%.17g")
    choice=dict(cap=cap,passed=passed,fold_wins=win,stats=stats,folds=by_fold,early_sha256=sha("early.json"))
    write("choice.json",choice)
    print("day3",stats,win,passed,flush=True)


def audit():
    choice=read("choice.json")
    if choice["early_sha256"]!=sha("early.json"):
        raise ValueError("Early evidence changed after freeze")
    cap=choice["cap"]
    d4,n=compare(4,[cap])[cap]
    early_result=read("early.json")
    early_row=next(r for r in early_result["trials"] if r["gap_cap"]==cap)
    days=early_row["days"].copy()
    days["3"]=choice["stats"]
    days["4"]=summarize(d4,n)
    frame=pd.concat([pd.read_csv(OUT/f"early_{cap:g}.csv.gz",float_precision="round_trip"),
                     pd.read_csv(OUT/"day3.csv.gz",float_precision="round_trip"),d4],ignore_index=True)
    f=summarize(frame)
    fw=summarize(frame[frame.day>0])
    result=dict(cap=cap,passed_d3=choice["passed"],frozen_sha256=sha("choice.json"),days=days,all=f,forward=fw)
    result["days_beating_v12"]=sum(s["vs_v12"]["mean"]>EPS for s in days.values())
    if choice["passed"] and days["4"]["vs_v12"]["mean"]>EPS and days["4"]["vs_blend99"]["mean"]>EPS and fw["vs_v12"]["mean"]>EPS:
        pred,swaps=Boundary("test").predict(cap)
        if not np.isfinite(pred).all(): raise ValueError("Nonfinite test scores")
        np.save(OUT/"scores_test.npy",pred)
        result["test"]=dict(exchanges=int(swaps.sum()),sha256=sha("scores_test.npy"))
    write("report.json",result)
    frame.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    print("day4",days["4"],"pooled",f,"test",result.get("test"),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("early","confirm","audit"))
    stage=cli.parse_args().stage
    {"early":early,"confirm":confirm,"audit":audit}[stage]()
