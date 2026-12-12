"""Rescore V209 under the already prepared V200 masks. V223 has no history inputs."""
from v209.checks import proxy, masks, plans, changes, signals, continuous, codes
from v210.against import ANCHOR, ordered
from v200.evaluate import CUTS, sample, scenarios, report
from v223.rule import (NAMES, np, pd, ROOT, OUT, apply, effects, rerank, middle,
                       digest, write, freeze)

DEST = OUT.parent / "checks"


def factory(b, a, key, ix, small):
    # All selected displays are complete, preserving all the competing prices.
    d = {k: v[ix] for k, v in effects(b, a).items()}
    text = codes()[small.d.rows]
    indicators = masks(proxy(b, key == "gap")[ix])
    controls = {}
    for h in CUTS:
        v = a[ix].copy()
        v[(v[:, 8] > 0) & (v[:, 10] < h), 8] = 0
        controls[h] = (signals(small, v, text), plans(indicators, v[:, 8] == 0)["directed"],
                       changes(small, v)["combined"])

    def score(base, h):
        step, catalog, personal = controls[h]
        first = continuous(small, base, step)
        second = ordered(small, first, rerank(small, first, catalog))
        ref = ordered(small, first, middle(small, second, personal))
        return dict(v209=ref, **apply(small, ref, d))
    return score


def confirm(key, data):
    archive = ROOT / "results_v209/checks"
    def reference(path):
        t = pd.read_csv(path, dtype={"scenario": str})
        return t[(t.model == "joint") & (t.ref == "v201")]
    expected = reference(archive / f"{key}.csv").set_index("scenario")
    repeats = reference(archive / f"{key}_masks.csv").sort_values("rep")
    tab, draw = scenarios(data["v209"])
    np.testing.assert_allclose(draw[:, :, 0].mean(1), repeats.ndcg, atol=2.e-15, rtol=0.)
    for s, m in tab.items():
        assert abs(m[:, 0].mean() - expected.at[s, "ndcg"]) < 1.e-14
    for name in ("inside", "protected"):
        np.testing.assert_array_equal(data[name][:, :, 2:], data["v209"][:, :, 2:])


def run():
    freeze()
    DEST.mkdir(exist_ok=True, parents=True)
    gapdir = OUT.parent / "gap"
    gapdir.mkdir(exist_ok=True)
    gap = pd.read_csv(OUT / "gap.csv", float_precision="round_trip")
    assert gap.v209.nunique() == 1
    full = gap[["model", "ndcg"]].copy()
    full.loc[len(full)] = ["v209", gap.v209.iloc[0]]
    full.to_csv(gapdir / "full.csv", index=False)
    combined = pd.read_csv(OUT / "per_query.csv.gz", float_precision="round_trip").set_index("query_index")
    ref = pd.read_csv(ANCHOR / "per_query.csv.gz", float_precision="round_trip").set_index("query_index")
    combined["v209"] = ref.loc[combined.index, "joint"]
    combined[["v209", *NAMES]].to_csv(DEST / "per_query.csv.gz", float_format="%.17g")

    samples, ids = {}, {}

    def emit(tag, keys):
        rows, repeats = report(samples, ids, NAMES, keys)
        table = pd.DataFrame(rows).rename(columns={"v183": "v209"})
        part = pd.DataFrame(repeats).rename(columns={"v183": "v209"})
        table.to_csv(DEST / f"{tag}.csv", index=False)
        part.to_csv(DEST / f"{tag}_masks.csv", index=False)
        show = ["model", "delta", "weighted", "low95", "high95", "contact_delta"]
        print(tag, table[table.scenario == "test_mix"][show].round(8).to_string(index=False),
              part.assign(positive=part.delta > 0).groupby("model").positive.sum().to_dict(), flush=True)

    for key in ["gap", "d3", "d4"]:
        raw, meta = sample(key, factory, DEST, ["v209", *NAMES])
        confirm(key, raw)
        raw["v183"] = raw.pop("v209")  # report() accepts this one reference key.
        samples[key], ids[key] = raw, meta
        emit(key, [key])
    emit("late", ["d3", "d4"])
    write(DEST / "recipe.json", dict(anchor="V209 joint", variants=NAMES, cuts=CUTS,
          sources={k: digest(ROOT / k) for k in ("v223/masked.py", "v209/checks.py", "v200/evaluate.py")},
          design=digest(OUT / "frozen.json")))


if __name__ == "__main__":
    run()
