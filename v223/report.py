"""Consolidate the predeclared V223 gate, slot counts and mask checks."""
from v223.context import np, pd, OUT


def main():
    pairs = pd.read_csv(OUT / "vs_v209.csv", dtype={"period": str}, float_precision="round_trip")
    days = pd.read_csv(OUT / "actions_vs_v209.csv")
    gap = pd.read_csv(OUT / "gap.csv").set_index("model")
    direct, gate, stress = [], [], []
    for model, subset in pairs.groupby("model"):
        p = subset.set_index("period")
        acts = days[days.name == model]
        for period, group in [(str(k), f) for k, f in acts.groupby("day")] + [
            ("early", acts[acts.day < 3]), ("late", acts[acts.day >= 3]), ("all", acts)]:
            n = group.n.sum()
            opens, contacts = group.weighted_opens.sum()/n, group.weighted_contacts.sum()/n
            assert np.isclose(opens + contacts, p.at[period, "delta"], rtol=0., atol=3.e-15)
            assert n == p.at[period, "n"]
            direct.append(dict(period=period, model=model, n=n, open_delta=opens, contact_delta=contacts,
                               open_slots=group.open_slots.sum(), contact_slots=group.contact_slots.sum()))
        checks = {}
        for tag in ["gap", "d3", "d4", "late"]:
            d = OUT.parent / "checks"
            t = pd.read_csv(d / f"{tag}.csv", dtype={"scenario": str})
            rep = pd.read_csv(d / f"{tag}_masks.csv")
            q = t[t.model == model].set_index("scenario")
            r = rep[rep.model == model].delta
            assert len(r) == 12 and len(q) == 7
            assert abs(q.at["test_mix", "delta"] - r.mean()) < 2.e-15
            if tag == "gap":
                base = gap.at[model, "delta"]
            else:
                base = p.at[{"d3": "3", "d4": "4", "late": "late"}[tag], "delta"]
            assert abs(q.at["full", "delta"] - base) < 2.e-15
            row = q.loc["test_mix"]
            checks[tag] = row.delta
            stress.append(dict(period=tag, positive_masks=int((r > 0).sum()),
                               min_mask=r.min(), max_mask=r.max(), **row.to_dict()))
        x = p.delta
        folds = int((x[[f"d3_{i}" for i in range(5)]] > 0).sum())
        w = p.weighted_delta
        tests = dict(early=x["early"], d3=x["3"], d4=x["4"], all=x["all"], late=x["late"],
                     late_weighted=w["late"], all_weighted=w["all"], gap=gap.at[model, "delta"])
        passed = folds >= 3 and min(tests.values()) > 0
        gate.append(dict(model=model, passed=passed, positive_d3_folds=folds, **tests,
                         gap_masked=checks["gap"], late_masked=checks["late"]))
    for label, rows in [("direct", direct), ("gate", gate), ("masked", stress)]:
        table = pd.DataFrame(rows)
        table.to_csv(OUT.parent / f"{label}.csv", index=False)
        show = table if label == "gate" else table[table.model == "memory"]
        print(label, show.round(9).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
