"""Prespecified V236 order restrictions on V248 and on its V241-guarded counterpart."""
import argparse
import json
from v233.base import (current, paired, cold, ROOT, trial, write, digest, np, pd,
                       ordered, PreparedNDCG, observe, original, ci)
from v248.stack import OUT as ANCHOR, archived, changes, read, devices, shifts
from v241.guard import variants, proposals, forecasts
from v236.policy import assemble
from v236.predict import majority
from v247.paired import changes as versus

OUT = ROOT / "results_v251/stack"
NAMES = ["matched", "majority", "double"]
PRIOR = {"v240":(ROOT/"results_v240/order","demand"),
         "v241":(ROOT/"results_v241/guard","double"),"matched":(ANCHOR,"penalty")}
FILES = ["v251/stack.py","v251/contacts.py","v251/masked.py","v248/stack.py",
         "v241/blocks.py","v241/guard.py","v240/rules.py","v237/diagnose.py",
         "v236/policy.py","v236/predict.py","v235/rules.py","v233/base.py",
         "v233/masked.py","v247/paired.py"]
SPEC = dict(primary="majority", anchor="V248 penalty, and separately V225 memory",
    candidates=NAMES, source={p:digest(ROOT/p) for p in FILES},
    inherited={k:digest(f/"per_query.csv.gz") for k,(f,_) in PRIOR.items()},
    design="No new threshold or search. All dates in prior use for parent methods. "
           "Primary uses the V236 penalty review on the continuous V240 scores. "
           "Second candidate first applies V241 double to V240 changes, retains the original scale, "
           "then applies the same V236 review. Matched must reproduce V248 penalty.",
    criteria="Against V248 and V225 assess early, D3 including at least three positive parts, D4, "
             "all, late, weighted all and late, D0 to D4. Require positive masked late and gap. "
             "Check direct discounted contacts all and late, slots, and compare to ordinary history. "
             "Dates repeatedly used. Compare to V248 for any claim of incremental improvement.")


def freeze(create=False):
    path = OUT/"frozen.json"
    if create and not path.exists():
        write(path,SPEC)
    if json.loads(path.read_text()) != SPEC:
        raise RuntimeError("The V251 experiment or an input changed after the freeze")


def combine(b,s,demand,penalty,prob,extras=False):
    plan = proposals(b,s,demand)
    guarded = variants(plan,prob)[0]["double"]
    first = ordered(b,s,plan.proposal)
    second = ordered(b,s,guarded)
    def review(base):
        return assemble(b,base,penalty,prob[:,:,2],{"majority":[3,2]})["majority"]
    candidates = dict(matched=first+penalty, majority=review(first), double=review(second))
    if not extras:
        return candidates
    np.testing.assert_array_equal(first,archived(b,s,demand))
    np.testing.assert_array_equal(candidates["majority"],majority(b,first,penalty,prob))
    np.testing.assert_array_equal(candidates["double"],majority(b,second,penalty,prob))
    return dict(v225=s,v240=first,v241=second,**candidates)


class Runner:
    def __init__(self):
        self.obs = {}
        self.meta = original().set_index("query_index")

    def predict(self,b,a,s,gap=False):
        key = "gap" if gap else str(b.d.name)
        assert key not in self.obs
        demand = changes(a,read(key))["demand"]
        penalty = shifts(b,a,devices(b))["penalty"]
        states = combine(b,s,demand,penalty,forecasts(b,gap),True)
        m = PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok = m.ideal>0
        qid = m.group_ids[ok]
        filename = "gap_query.csv.gz" if gap else "per_query.csv.gz"
        for name,(folder,k) in PRIOR.items():
            table = pd.read_csv(folder/filename,float_precision="round_trip").set_index("query_index")
            np.testing.assert_allclose(m.per_query(states[name])[ok],table.loc[qid,k],atol=2.e-15,rtol=0.)
        scores = {k:observe(b,m,ok,v) for k,v in states.items()}
        group = self.meta.loc[qid,"component"].to_numpy()
        from v251.contacts import capture
        self.obs[key] = capture(b,m,ok,scores,states,group)
        print("checked",key,flush=True)
        return {k:states[k] for k in NAMES}


def main():
    from v251.contacts import save
    freeze()
    engine=Runner()
    trial("v251/stack.py",SPEC,OUT,lambda b,a,z:engine.predict(b,a,current(b,a,z)),NAMES)
    paired(OUT,NAMES)
    cold(OUT,lambda b,a,s:engine.predict(b,a,s,True))
    versus(OUT,NAMES,ANCHOR,"penalty","v248")
    for model,(folder,k) in list(PRIOR.items())[:2]:
        versus(OUT,NAMES,folder,k,model)
    save(engine.obs,OUT)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("step",choices=["freeze","run"])
    if cli.parse_args().step=="freeze":
        freeze(True)
    else:
        main()
