"""Frozen V258 experiment with the V248 score as the reference."""
import argparse
import hashlib
import json
from v258.rule import NAMES, predictions, checks
from v258.diagnose import capture, save, movements
from v250.base import (ROOT, np, pd, report, read, devices, changes, shifts, archived,
                       dataset, score, digest, write, PreparedNDCG, v225)
from v233.base import original, ordered, observe
from v237.diagnose import forecasts

OUT=ROOT/"results_v258/entry"
FILES=["v258/"+k+".py" for k in ("stack","rule","diagnose","masked","summary")]
FILES+=["v250/base.py","v250/masked.py","v251/contacts.py","v248/stack.py","v240/rules.py",
        "v235/rules.py","v237/diagnose.py","v233/base.py","v233/masked.py","v247/paired.py"]
SPEC=dict(primary="withdraw",candidates=NAMES,anchor="V248 penalty, also V225 memory",
    inputs={k:digest(ROOT/k) for k in FILES},
    motivation=digest(ROOT/"results_v251/stack/mechanism.csv"),
    prior="V251 showed that four downward moves of contacts with unchanged V240 scores and "
          "at least one of places 2–3 contributed -20.19 per million on D3–4. This is an adaptive "
          "follow-up using known validation outcomes. No threshold fitting. Freeze before any V258 "
          "ranking, evaluate D0–2 first, and carry every candidate to D3, D4, gap and masks.",
    design="V240 applies its exact +0.10 bonus or -0.10 penalty to positions 2–10. "
           "Withdraw removes the bonus once for entrants to places 2–3 from below. "
           "Cap selects places 2–3 without promotion bonuses from below, then keeps V240 order at "
           "4–10 among the remaining members. Broad selects places 2–3 without any promotion bonuses "
           "and retains price order for 4–10. Review accepts the unrestricted order instead of cap "
           "if at least two of the three V6 forecasts expect nonnegative change in discounted contacts "
           "from its extra moves. Every stage restores V225 continuous score values by position, "
           "then subtracts the identical V235 penalty. No other changes.",
    criteria="Against V248 and V225 positive early, D3 and at least three positive D3 parts, D4, "
             "all, late, weighted all and late, gap, masked late and gap. Direct contact gain "
             "nonnegative on all and late. Report movements and the price of changing the first "
             "three members. All comparisons are exploratory.")


def freeze(create=False):
    path=OUT/"frozen.json"
    if create and not path.exists():
        write(path,SPEC)
    if json.loads(path.read_text())!=SPEC:
        raise RuntimeError("The V258 experiment or an input changed after the freeze")


def run_once(b,a,base,gap=False):
    key="gap" if gap else str(b.d.name)
    s=v225(key)
    demand=changes(a,read(key))["demand"]
    penalty=shifts(b,a,devices(b))["penalty"]
    prob=forecasts(b,gap)
    candidates,matched,state=predictions(b,s,demand,penalty,prob,ordered,verify=True)
    np.testing.assert_array_equal(matched,base)
    np.testing.assert_array_equal(archived(b,s,demand)+penalty,base)
    return s,candidates,state,demand,penalty


def check_scores(key,candidates):
    return {f"{key}_{name}":hashlib.sha256(v.astype("<f8").tobytes()).hexdigest()
            for name,v in candidates.items()}


def early():
    freeze()
    checks()
    rows,hashes=[],{}
    for day in range(3):
        b,a,_=dataset(day)
        base=score(b)
        s,proposals,*_=run_once(b,a,base)
        hashes.update(check_scores(str(day),proposals))
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=m.ideal>0
        ref=observe(b,m,ok,base)
        for name,val in proposals.items():
            delta,direct,opened,called=(observe(b,m,ok,val)-ref).T
            rows.append(dict(day=day,model=name,n=len(delta),delta=delta.mean(),
                direct=direct.mean(),opened=opened.sum(),called=called.sum(),
                wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
        print("checked",day,flush=True)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/"early.csv",index=False)
    write(OUT/"early_hashes.json",hashes)
    print(table.round(8).to_string(index=False),flush=True)


def run():
    freeze()
    hashes=json.loads((OUT/"early_hashes.json").read_text())
    records,motion={},[]
    meta=original().set_index("query_index")
    def predict(b,a,base,gap):
        key="gap" if gap else str(b.d.name)
        s,candidates,state,demand,penalty=run_once(b,a,base,gap)
        if key in list("012"):
            for name,value in check_scores(key,candidates).items():
                assert value==hashes[name]
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=m.ideal>0
        qid=m.group_ids[ok]
        states=dict(v225=s,v248=base,**candidates)
        measured={k:observe(b,m,ok,val) for k,val in states.items()}
        records[key]=capture(b,m,ok,measured,states,meta.loc[qid,"component"].to_numpy())
        motion.extend(dict(period=key,**row) for row in movements(b,m,a,state,demand,penalty,base,candidates))
        print("verified",key,flush=True)
        return candidates
    report("v258/stack.py",SPEC,OUT,NAMES,predict)
    save(records,motion,OUT)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("step",choices=["freeze","early","run"])
    command=cli.parse_args().step
    if command=="freeze":
        freeze(True)
    elif command=="early":
        early()
    else:
        run()
