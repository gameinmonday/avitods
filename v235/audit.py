"""Check public V235 offsets against exploratory grouped implementation. No labels needed."""
import argparse
import hashlib
import json
from types import SimpleNamespace as NS
from v235.predict import np, pd, ROOT, raw, offsets, test, prior_award
from v235.encode import OUT, read, extract
from v235.rules import shifts
from v235.parse import CATEGORIES, checks
from v223.memory import adjustments as old
from v223.context import read as earlier
from v223.audit import archive, structure, sha

DEST = OUT.parent/"audit"


def evaluate(part):
    DEST.mkdir(exist_ok=True, parents=True)
    checks()
    a = archive("X",part)
    b = structure(archive("g",part),part)
    x = raw(part,len(a))
    np.testing.assert_array_equal(x.group,b.d.group)
    np.testing.assert_array_equal(x.day,archive("day",part))
    np.testing.assert_array_equal(x.price,a[:,1])
    np.testing.assert_array_equal(x.category,a[:,3])
    print("raw aligned",part,len(a),flush=True)
    delta = offsets(x)
    if part == "test":
        actual = test(b,a)
        for k in delta:
            np.testing.assert_array_equal(delta[k],actual[k])
        del actual
        reference = extract("test",a[:,3],np.ones(len(a),bool))
    rec = {}
    local_prior = prior_award(x)
    for day in sorted(np.unique(x.day)):
        i = np.flatnonzero(x.day == day)
        group = b.d.group[i]
        sub = NS(d=NS(group=group,name=str(day)))
        want = read(sub) if part=="train" else reference[i]
        np.testing.assert_array_equal(x.rows[i],want)
        truth = shifts(sub,a[i],want)
        rec[int(day)] = r = dict(rows=len(i),queries=len(np.unique(group)))
        if part == "train":
            credited = old(sub,x.price[i].astype(float),earlier(sub))["memory"] > 0
            relevant = np.isin(x.category[i],CATEGORIES)
            r["prior_mismatch"] = int(np.sum((credited != local_prior[i]) & relevant))
            r["prior_mismatch_local"] = int(np.sum((credited != local_prior[i]) & (delta["local"][i]!=0)))
        for k, v in delta.items():
            np.testing.assert_array_equal(v[i],truth[k])
            moves = v[i]
            r[k] = dict(plus=int((moves>0).sum()),minus=int((moves<0).sum()),
                        queries=int(len(np.unique(group[moves != 0]))))
        print(day, r["local"],r.get("prior_mismatch"),flush=True)
    files = ["v235/"+k+".py" for k in ["predict","audit","parse","encode","peers","rules"]]
    files += ["v223/audit.py","v223/measures.py"]
    (DEST/f"{part}.json").write_text(json.dumps(dict(rows=len(a),queries=len(b.starts),
        days=rec, equal_numeric_descriptors=True, equal_every_offset=True,
        parsers=["v223/measures.py","v235/parse.py"],code={p:sha(ROOT/p) for p in files},
        data=sha(ROOT/f"data/{part}.csv.gz"),
        f8_sha256={k:hashlib.sha256(v.astype("<f8").tobytes()).hexdigest() for k,v in delta.items()}),
        indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part",choices=["train","test"])
    evaluate(cli.parse_args().part)
