"""Validate the public ranking function. No packed outputs or predictions are written."""
import argparse
import hashlib
import io
import json
from v223.audit import archive, structure, sha
from v235.encode import extract
from v235.rules import shifts
from v236.predict import majority, test
from v236.context import OUT, ROOT, np, read, dataset, inputs, heads
from v236.policy import assemble

TARGET = OUT.parent/"audit"


def checksum(v):
    buf = io.BytesIO()
    np.save(buf,v,allow_pickle=False)
    return hashlib.sha256(buf.getbuffer()).hexdigest()


def stats(b,s,d,p,result):
    wanted = assemble(b,s,d,p,{"majority":[3,2]})["majority"]
    np.testing.assert_array_equal(result,wanted)
    pos = np.arange(len(s))-np.repeat(b.starts,b.sizes)
    before = np.lexsort((b.d.item,-s,b.d.group))
    new = np.lexsort((b.d.item,-result,b.d.group))
    full = np.lexsort((b.d.item,-(s+d),b.d.group))
    r0,r1 = np.empty_like(pos),np.empty_like(pos)
    r0[before]=pos
    r1[new]=pos
    touched = np.logical_or.reduceat((new!=before)&(pos<10),b.starts)
    approved = np.logical_or.reduceat((new!=full)&(pos<10),b.starts)
    return dict(rows=len(s),displays=len(b.starts),penalized=int((d<0).sum()),
        eligible=int(np.logical_or.reduceat(d<0,b.starts).sum()),
        changed=int(touched.sum()),changed_first=int((new[b.starts]!=before[b.starts]).sum()),
        positions=int(((new!=before)&(pos<10)).sum()),
        changed_set=int(np.logical_or.reduceat((r0<10)!=(r1<10),b.starts).sum()),
        changed_from_full=int(approved.sum()),entries=int(((r0>=10)&(r1<10)).sum()),
        rank_npy_sha256=checksum(result),order_npy_sha256=checksum(new))


def train(key):
    b,a,_ = dataset(4 if key=="gap" else int(key))
    s = read(key)
    d,p = inputs(b,a,key=="gap")
    # Repeat independent data alignment, with the three full probability matrices.
    if key=="gap":
        prob = np.stack([np.load(f"/tmp/gap98/gap_networks/{i}.npy") for i in [20262,67031,67049]])
    else:
        prob = heads(b)
    np.testing.assert_array_equal(p,prob[:,:,2])
    rank = majority(b,s,d["penalty"],prob)
    item = stats(b,s,d["penalty"],p,rank)
    print("verified",key,item["changed"],flush=True)
    return item


def evaluate():
    b=structure(archive("g","test"),"test")
    a=archive("X","test")
    path=ROOT/"results_v225/decision/memory"
    s=np.load(path/"scores.npy")
    assert checksum(s)==json.loads((path/"export.json").read_text())["score_vector_sha256"]
    prob=heads(b)
    ref=json.loads((ROOT/"results_v178/decision/vs_v171.json").read_text())
    assert checksum(prob)==ref["head_sha256"]
    rank=test(b,a,s,prob)
    d=shifts(b,a,extract("test",a[:,3],np.ones(len(s),bool)))["penalty"]
    item=stats(b,s,d,prob[:,:,2],rank)
    print("verified test",item,flush=True)
    return dict(test=item,head_sha256=checksum(prob),baseline_sha256=checksum(s))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("part",choices=["train","test"])
    part=cli.parse_args().part
    TARGET.mkdir(exist_ok=True,parents=True)
    summary=evaluate() if part=="test" else {k:train(k) for k in [*list("01234"),"gap"]}
    files=["v236/"+k+".py" for k in ("predict","audit","policy","context")]
    files+=["v235/predict.py","v235/parse.py","v223/measures.py"]
    (TARGET/f"{part}.json").write_text(json.dumps(dict(equal_every_rank=True,
        sources={path:sha(ROOT/path) for path in files},**summary),indent=2,allow_nan=False)+"\n")
