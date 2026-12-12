"""Constrained V235 price adjustments on the verified continuous V225 scores."""
import argparse
from v235.validate import freeze, digest, masked, summary
from v236.early import CHOICES
from v236.context import ROOT, OUT, inputs
from v236.policy import apply

INHERITED = dict(
    stable=["local","stable3"], cost=["penalty","stable3"],
    set_only=["local","set"], leader=["penalty","stable1"], extra=["merge","set"],
    rescue=["penalty","rescue3"], majority=["penalty","majority3"],
    review=["penalty","rescue1"])
SETTINGS = {name:[source,*CHOICES[policy]] for name,(source,policy) in INHERITED.items()}
NAMES = list(SETTINGS)
FILES = ["v236/"+k+".py" for k in ("trial","context","policy","early")]
FILES += ["v235/"+k+".py" for k in ("validate","rules","encode","parse","peers")]
FILES += ["v233/base.py","v233/masked.py","v70/consensus.py","v223/measures.py"]
SPEC = dict(primary="stable", anchor="V225 memory", candidates=NAMES, settings=SETTINGS,
    files={p:digest(ROOT/p) for p in FILES}, prescreen=digest(OUT/"screen.csv"),
    inherited={k:digest(ROOT/f"results_v235/roles/{k}") for k in
               ["frozen.json","vs_v225.csv","gap.csv"]},
    motivation="Observed V235 local on D3–4 as well as D0–2. Its small direct contact loss also "
               "appeared when only ranks 4 to 10 changed. Adaptive follow-up, not a new holdout. "
               "Restrict the proposed order to the high-discount prefix and top-ten membership.",
    selection="30 settings including three existing controls on D0–2, no V236 on D3–4. "
              "Stable recovers +117.7 per million and zero change in contact gain on 28 wins and 9 losses. "
              "Penalty with rescue had +130.8 and no change in contact gain, but requires V6 estimates. "
              "Stress with eight noisy draws was mixed for every setting with nonnegative direct gain.",
    method="First apply the V235 source shift. Keep its top h and the new set of ten. Minimize "
           "inversions elsewhere by returning to the order in V225 within remaining members and tail "
           "separately. h=0 keeps only the set. Number of votes 4 means never restore the extra "
           "movement. Votes 1 or 2 restore the full V235 proposal iff enough original V6 forecasts "
           "approve its additional discounted contact change. No adjustment of V225 weights.",
    gate="As V235. Positive early, D3 including at least 3/5 parts, D4, normal and weighted late and all, "
         "D0 to D4. Require positive masked late and gap, and nonnegative direct contacts all and late. "
         "Multiple tests and adaptive reuse of known dates. Report uncertainty and concentration.")


def predict(b,a,s,gap=False):
    return apply(b,s,*inputs(b,a,gap),SETTINGS)


def factory(b,a,key,ix,small):
    d,p = inputs(b,a,key=="gap")
    chosen = {v[0] for v in INHERITED.values()}
    delta = {k:d[k][ix] for k in chosen}
    contact = p[:,ix]
    return lambda s,cut: apply(small,s,delta,contact,SETTINGS)


def trial():
    # The gap uses a separate set of V6 forecasts. Derive the split from the wrapper,
    # never from the scores or from the labels.
    from v235.validate import early_check, current, trial as benchmark, paired, cold
    freeze(OUT,SPEC)
    def score(b,a,z):
        s = current(b,a,z)
        methods = predict(b,a,s)
        early_check(b,s,methods,OUT,"screen",INHERITED)
        print("checked",b.d.name,flush=True)
        return methods
    benchmark("v236/trial.py",SPEC,OUT,score,NAMES)
    paired(OUT,NAMES)
    cold(OUT,lambda b,a,s:predict(b,a,s,True))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=["freeze","run","masked","summary"])
    command = cli.parse_args().step
    if command == "freeze":
        freeze(OUT,SPEC,True)
    if command == "run":
        trial()
    if command == "masked":
        masked(SPEC,OUT,NAMES,factory)
    if command == "summary":
        summary(OUT)
