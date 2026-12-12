"""Transfer V240 and V248 to V224's six rolling splits. No model is fitted here."""
import argparse
import gc
import json
import resource

from v259.archive import ROOT, OUT, SPLITS, build, archive, penalties


FILES = (
    "v259/archive.py", "v259/measure.py", "v259/transport.py", "evaluate.py",
    "v27/uncertainty.py", "v180/context.py", "v213/measure.py", "v213/proxy.py",
    "v222/guard.py", "v223/rule.py", "v224/measure.py", "v224/transport.py",
    "v235/parse.py", "v235/predict.py", "v240/build.py", "v240/peers.cpp", "v240/rules.py",
    "v248/stack.py", "v248/decision.py",
)


def provenance():
    return dict(
        primary="combined minus memory on the simplified V224 base",
        isolated_effects=["demand minus memory", "combined minus demand", "solo minus memory",
                          "combined minus solo", "combined minus demand minus solo plus memory"],
        fixed="V240 demand in positions 2-10, restore score scale, then V235 penalty on all rows",
        selection="No fit, parameter changes, or selection. All evaluation days reused.",
        splits=[dict(history=list(range(h)), skipped=list(range(h, d)), day=d) for h, d in SPLITS],
        pooling="Within gap only. Every distinct eligible search has weight one.",
        source={path: build.sha(ROOT / path) for path in FILES})


def execute():
    parser = argparse.ArgumentParser(description=__doc__)
    # v213.measure.baseline takes the same positional argument for its D0 to D4 score archive.
    parser.add_argument("gap_root", nargs="?", help="Directory holding the original V98 v3/final_test.npy")
    parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    design = provenance()
    demand, logs = archive()
    penalty, digest = penalties()
    gc.collect()
    from v259.measure import run
    summary, effects = run(demand, penalty)
    assert provenance() == design
    summary.to_csv(OUT / "summary.csv", index=False)
    effects.to_csv(OUT / "effects.csv", index=False)
    design.update(archives=logs, penalty_sha256=digest, v224_verified=True,
                  outputs={f: build.sha(OUT / f) for f in ("summary.csv", "effects.csv")})
    (OUT / "receipt.json").write_text(json.dumps(design, indent=2, allow_nan=False) + "\n")
    print(summary.round(8).to_string(index=False), flush=True)
    print("Peak RSS MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True)


if __name__ == "__main__":
    execute()
