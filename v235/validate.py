"""Common compact, paired V225 evaluation and predeclared early consistency checks."""
import json
from v233.base import (ROOT, np, pd, current, paired, cold, trial, write, digest,
                       PreparedNDCG, observe)
from v233.masked import evaluate


def freeze(folder, spec, create=False):
    path = folder / "frozen.json"
    if not path.exists():
        if not create:
            raise RuntimeError("Run the early diagnostics and freeze first")
        write(path,spec)
    if json.loads(path.read_text()) != spec:
        raise ValueError("Source or design changed after freezing")


def early_check(b, s, predictions, folder, tag, inherited):
    if int(b.d.name) > 2:
        return
    m = PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok = m.ideal > 0
    ref = observe(b,m,ok,s)
    for k,x in predictions.items():
        name, policy = inherited[k]
        stats = pd.read_csv(folder/f"{tag}_daily.csv", float_precision="round_trip")
        r = stats[(stats.model == name) & (stats.policy == policy) &
                  (stats.day == int(b.d.name)) & (stats.rep == 0)]
        assert len(r) == 1
        row = r.iloc[0]
        d = observe(b,m,ok,x) - ref
        assert abs(d[:,0].sum() - row.gain) < 1.e-12
        assert abs(d[:,1].sum() - row.contact) < 1.e-12
        assert d[:,3].sum() == row.slots
        assert (d[:,0] > 1.e-14).sum() == row.wins
        assert (d[:,0] < -1.e-14).sum() == row.losses


def run(file, spec, folder, names, predict, tag, inherited):
    freeze(folder,spec)
    def score(b,a,z):
        s = current(b,a,z)
        methods = predict(b,a,s)
        early_check(b,s,methods,folder,tag,inherited)
        print("checked", b.d.name, len(methods), flush=True)
        return methods
    trial(file,spec,folder,score,names)
    paired(folder,names)
    cold(folder,predict)


def masked(spec, folder, names, factory):
    freeze(folder,spec)
    evaluate(folder,names,factory)


def summary(folder):
    t = pd.read_csv(folder/"vs_v225.csv",float_precision="round_trip",dtype={"period":str})
    cold = pd.read_csv(folder/"gap.csv",float_precision="round_trip").set_index("model")
    actions = pd.read_csv(folder/"actions_vs_v225.csv",float_precision="round_trip")
    output, direct, masks = [], [], []
    for model, x in t.groupby("model"):
        p = x.set_index("period")
        delta = p.delta
        folds = int((delta[[f"d3_{i}" for i in range(5)]] > 0).sum())
        a = actions[actions.name == model]
        gains = {}
        for tag, data in [("early",a[a.day<3]), ("late",a[a.day>=3]), ("all",a)]:
            z = data[["n","weighted_opens","weighted_contacts","open_slots","contact_slots"]].sum()
            contact = z.weighted_contacts/z.n
            opens = z.weighted_opens/z.n
            assert abs(contact+opens-delta[tag]) < 1.e-14
            gains[tag] = contact
            direct.append(dict(period=tag,model=model,open_delta=opens,contact_delta=contact,
                        open_slots=int(z.open_slots),contact_slots=int(z.contact_slots)))
        stress = {}
        repeats = {}
        tests = dict(early=delta["early"], d3=delta["3"], d4=delta["4"], all=delta["all"],
            late=delta["late"], weighted_all=p.at["all","weighted_delta"],
            weighted_late=p.at["late","weighted_delta"], gap=cold.at[model,"delta"])
        for tag in ["gap", "d3", "d4", "late"]:
            loc = folder.parent/"checks"
            chart = pd.read_csv(loc/f"{tag}.csv",dtype={"scenario":str},float_precision="round_trip")
            f = chart[chart.model==model].set_index("scenario")
            assert abs(f.at["full","delta"] - tests[tag]) < 1.e-14
            seq = pd.read_csv(loc/f"{tag}_masks.csv",float_precision="round_trip")
            r = seq[seq.model==model].delta
            assert len(r) == 12 and abs(f.at["test_mix","delta"] - r.mean()) < 2.e-15
            repeats[tag] = int((r>0).sum())
            stress[tag] = r.mean()
            masks.append(dict(period=tag, positive=repeats[tag], worst=r.min(), best=r.max(),
                              **f.loc["test_mix"].to_dict()))
        works = folds >= 3 and min(tests.values()) > 0
        transfer = min(stress["gap"],stress["late"]) > 0
        contacts = min(gains["all"],gains["late"]) >= -1.e-14
        output.append(dict(model=model,unmasked=works, robust=transfer, contacts=contacts,
                           passes=works and transfer and contacts, folds=folds, **tests,
                           masked_late=stress["late"],masked_gap=stress["gap"],
                           contact_all=gains["all"],contact_late=gains["late"]))
    for label, rows in [("gate",output),("direct",direct),("masked",masks)]:
        frame = pd.DataFrame(rows)
        frame.to_csv(folder.parent/f"{label}.csv",index=False)
        if label == "gate":
            print(frame.round(8).to_string(index=False),flush=True)
