"""Price comparisons within device family, supported model and memory role."""
import argparse
from v235.encode import OUT, ROOT, read
from v235.rules import shifts, apply, LIMITED, NAMES
from v235.validate import freeze, digest, run, masked, summary

FILES = ["v235/"+k+".py" for k in ("trial","validate","encode","parse","peers","rules",
                                   "early","screen","preflight","confirm")]
FILES += ["v233/base.py", "v233/masked.py", "v223/measures.py"]
INHERITED = dict(local=["local","full"],penalty=["penalty","full"],merge=["merge","full"],
                 agreed=["agreed","full"],middle=["local","middle"],common=["common","middle"],
                 merge_middle=["merge","middle"])
SPEC = dict(primary="local", anchor="V225 memory", candidates=NAMES,
            files={p:digest(ROOT/p) for p in FILES},
            development="137 correlated D0–2 diagnostics, then 48 and 36 early ranking settings "
                        "with eight perturbations. Some repeated controls. No candidate ran on D3–4. "
                        "Old V225 union and V228 gap losses were diagnosed on known dates in V234.",
            choice="A cheaper competing offer of the same memory role and amount often explained "
                   "a negative residual. Limiting the comparison to recognized model codes and "
                   "counterbalancing a matched larger capacity improved NDCG at all three early dates. "
                   "Local +140 per million (72 wins and 35 losses), contact contribution -2.08 per million. "
                   "The same correction inside places 4–10 gave +28 per million. All deltas in V225 units.",
            settings=INHERITED,
            rule="Local at +/-0.10. Unless the candidate already has the V225 bonus or an explicit "
                 "amount or model conflict, subtract for a cheaper same role, family, model and amount, "
                 "and add for more capacity at no greater total when the same model was requested. "
                 "The latter condition requires at least three offers. Cancellation at overlap. "
                 "Controls isolate penalties, strengthen earned bonuses for an explicitly requested model, "
                 "require a model in the query, or preserve places 1–3 and top-ten membership.",
            gate="Positive early, D3 including at least 3/5 groups, D4, normal and weighted late and all, "
                 "D0 to D4. Require positive masked late and gap, and nonnegative direct contacts all and late. "
                 "Dates previously used, multiple designs evaluated.")


def predict(b,a,s):
    return apply(b,s,shifts(b,a,read(b)))


def factory(b,a,key,ix,small):
    d = {k:v[ix] for k,v in shifts(b,a,read(b)).items()}
    return lambda s,cut: apply(small,s,d)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=["freeze","run","masked","summary"])
    command = cli.parse_args().step
    if command == "freeze":
        for name in ["early_summary","preflight","confirm"]:
            assert (OUT/f"{name}.csv").is_file()
        freeze(OUT,SPEC,True)
    if command == "run":
        run("v235/trial.py",SPEC,OUT,NAMES,predict,"confirm",INHERITED)
    if command == "masked":
        masked(SPEC,OUT,NAMES,factory)
    if command == "summary":
        summary(OUT)
