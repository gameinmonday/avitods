"""Frozen V223 hypotheses following the two exploratory passes on D0–2."""
import argparse
import json
from v210.against import (ROOT, np, pd, current, rerank, middle, paired, cold, trial,
                          write, digest, PreparedNDCG)
from v223.context import read, OUT
from v223.memory import adjustments
from v223.value import adjustments as initial

NAMES = ["union", "inside", "protected", "memory", "pareto", "sticker"]
FILES = [
    "v223/measures.py", "v223/context.py", "v223/check.py", "v223/screen.py",
    "v223/detail.py", "v223/value.py", "v223/early_ndcg.py", "v223/memory.py",
    "v223/rule.py", "v210/against.py", "v209/combine.py", "v194/common.py",
]
SPEC = dict(
    primary="union", anchor="V209 joint", variants=NAMES,
    files={p: digest(ROOT / p) for p in FILES},
    early=("D0–2 top 16 only. 68 exploratory features and 67 follow-up cells. "
           "42 early NDCG comparisons including control combinations. "
           "Cheap price and low normalized rate z=4.51, memory z=4.84. "
           "More quantity at same or lower price in capacity, weight, volume, count and charge z=3.69. "
           "Early union +0.000485, 182 improved and 142 worse. Direct contact change -0.00000026."),
    rule=("Require no parsed query amount, >=3 one-quantity positive-price candidates "
          "and >=2 distinct amounts in the same display and unit family. "
          "Add 0.15 once for either storage below 90% of the median unit rate "
          "and no dearer than median total or for strictly more quantity at no higher cost "
          "than a smaller-item offer (storage, charge, weight, volume or count). "
          "Do not freeze top-ten membership for the primary. No history inputs to the offset."),
    controls=("inside and protected apply union only at 1-10 and 4-10. "
              "memory and pareto use one branch each. "
              "sticker uses median total only on all detected unit families, a broader control."),
    gate=("Relative to V209 require positive D0–2, D3 with at least 3 positive parts, D4, late and all, "
          "weighted late and all, and D0 to D4. Report contact gain separately, intervals and robustness. "
          "Historical dates reused. Do not select alternative thresholds on D3–4."),
)


def freeze(create=False):
    path = OUT / "frozen.json"
    if not path.exists():
        if not create:
            raise RuntimeError("Run the early diagnostics and freeze first.")
        for file in ("early_summary.csv", "detail/early_summary.csv", "selection.csv", "refine.csv"):
            assert (OUT / file).is_file()
        write(path, SPEC)
    if json.loads(path.read_text()) != SPEC:
        raise ValueError("The frozen source or design changed.")


def effects(b, a):
    p = a[:, 1].astype(float)
    rows = read(b)
    refined = adjustments(b, p, rows)
    first = initial(b, p, rows)
    delta = dict(union=refined["union"], memory=refined["memory"],
                 pareto=first["pareto"], sticker=first["sticker"])
    np.testing.assert_array_equal(delta["union"], np.maximum(delta["pareto"], delta["memory"]))
    return delta


def apply(b, s, d):
    return dict(union=s+d["union"], inside=rerank(b, s, d["union"]),
                protected=middle(b, s, d["union"]), memory=s+d["memory"],
                pareto=s+d["pareto"], sticker=s+d["sticker"])


def score(b, a, s):
    return apply(b, s, effects(b, a))


def ordinary(b, a, z):
    s = current(b, a, z)
    d = effects(b, a)
    results = apply(b, s, d)
    coverage = {k: dict(rows=int(np.count_nonzero(v)),
                        queries=int(np.logical_or.reduceat(v > 0, b.starts).sum()))
                for k, v in d.items()}
    write(OUT / f"coverage_{b.d.name}.json", coverage)
    if int(b.d.name) < 3:
        np.testing.assert_array_equal(s, np.load(OUT / f"early_base{b.d.name}.npy"))
        m = PreparedNDCG(b.d.group, b.d.item, b.d.y)
        ok = m.ideal > 0
        ref = m.per_query(s)[ok]
        for k, y in results.items():
            src = "selection" if k in ("pareto", "sticker") else "refine"
            label = "union" if k in ("inside", "protected") else k
            policy = {"inside": "ten", "protected": "middle"}.get(k, "full")
            table = pd.read_csv(OUT / f"{src}_daily.csv").set_index(["day", "model", "policy"])
            row = table.loc[(int(b.d.name), label, policy)]
            diff = m.per_query(y)[ok]-ref
            assert abs(diff.sum() - row.gain) < 1.e-12
            assert (diff > 1e-14).sum() == row.wins and (diff < -1e-14).sum() == row.losses
    print("verified", b.d.name, coverage, flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["freeze", "run"])
    command = p.parse_args().step
    freeze(create=command == "freeze")
    if command == "run":
        trial("v223/rule.py", SPEC, OUT, ordinary, NAMES)
        paired(OUT, NAMES)
        cold(OUT, score)
