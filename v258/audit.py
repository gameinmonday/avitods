"""Verify every continuous V258 review score by the alternative list implementation."""
import argparse
import hashlib
import io
from v258.stack import (ROOT,OUT,np,pd,freeze,v225,score,dataset,forecasts,changes,read,
                        archived,ordered,predictions,PreparedNDCG,digest,json)
from v258.predict import review,test
from v223.audit import archive,structure


def checksum(v):
    buf=io.BytesIO()
    np.save(buf,v,allow_pickle=False)
    return hashlib.sha256(buf.getbuffer()).hexdigest()


def verify(b,base,demand,penalty,prob,v248,result):
    methods,ref,_=predictions(b,base,demand,penalty,prob,ordered)
    np.testing.assert_array_equal(ref,v248)
    np.testing.assert_array_equal(result,methods["review"])
    old=np.lexsort((b.d.item,-v248,b.d.group))
    updated=np.lexsort((b.d.item,-result,b.d.group))
    pos=np.arange(len(result))-np.repeat(b.starts,b.sizes)
    before=np.empty_like(pos)
    before[old]=pos
    changed=np.logical_or.reduceat((old!=updated)&(pos<10),b.starts)
    members=np.logical_or.reduceat((before[updated]<10)!=(pos<10),b.starts)
    return dict(rows=len(result),queries=len(b.starts),score_changes=int((result!=v248).sum()),
            changed_ten=int(changed.sum()),changed_first=int((updated[b.starts]!=old[b.starts]).sum()),
            changed_positions=int(((old!=updated)&(pos<10)).sum()),changed_members=int(members.sum()),
            scores_npy_sha256=checksum(result),order_npy_sha256=checksum(updated))


def train(key):
    gap=key=="gap"
    b,a,_=dataset(4 if gap else int(key))
    base=v225(key)
    demand=changes(a,read(key))["demand"]
    v248=score(b,gap)
    penalty=np.where(archived(b,base,demand)!=v248,-.10,0.)
    prob=forecasts(b,gap)
    result=review(b,base,demand,penalty,prob)
    rec=verify(b,base,demand,penalty,prob,v248,result)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    file="gap_query.csv.gz" if gap else "per_query.csv.gz"
    prior=pd.read_csv(OUT/file,float_precision="round_trip").set_index("query_index")
    np.testing.assert_allclose(m.per_query(result)[ok],prior.loc[m.group_ids[ok],"review"],atol=2.e-15,rtol=0.)
    print("checked",key,rec["changed_ten"],flush=True)
    return rec


def exported(version,name):
    folder=ROOT/f"results_v{version}/decision/{name}"
    assert digest(folder/"scores.npy")==json.loads((folder/"export.json").read_text())["score_vector_sha256"]
    return np.load(folder/"scores.npy")


def evaluate():
    b=structure(archive("g","test"),"test")
    a=archive("X","test")
    base=exported(225,"memory")
    v248=exported(248,"penalty")
    folder=ROOT/"results_v240/test"
    meta=json.loads((folder/"review.json").read_text())
    path=folder/"directions.npy"
    assert digest(path)==meta["directions_sha256"]
    demand=.10*np.load(path).astype(float)
    v240=archived(b,base,demand)
    assert checksum(v240)==meta["sha256"]
    penalty=np.where(v240!=v248,-.10,0.)
    prob=forecasts(b)
    prior=json.loads((ROOT/"results_v178/decision/vs_v171.json").read_text())
    assert checksum(prob)==prior["head_sha256"]
    result=test(b,a,base,demand,prob)
    stats=verify(b,base,demand,penalty,prob,v248,result)
    print("checked test",stats,flush=True)
    return dict(test=stats,prior=checksum(base),reference=checksum(v248),forecasts=checksum(prob),
                demand_int8=digest(path))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("part",choices=["train","test"])
    part=cli.parse_args().part
    freeze()
    rec=evaluate() if part=="test" else {k:train(k) for k in [*list("01234"),"gap"]}
    target=OUT.parent/"audit"
    target.mkdir(exist_ok=True,parents=True)
    files=["v258/audit.py","v258/predict.py","v258/rule.py","v235/predict.py","v235/parse.py","v223/measures.py"]
    (target/f"{part}.json").write_text(json.dumps(dict(equal_every_score=True,
        code={p:digest(ROOT/p) for p in files},**rec),indent=2,allow_nan=False)+"\n")
