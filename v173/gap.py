"""Check V173 on the preserved D4 score from the D0-only V161 replay."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from v171 import gap as previous
from v171.gap import s,np,pd,restore146,restore150,restore161

NAMES=("all_items","other_half")
OUT=s.PROJECT/"results_v173/gap"
BASE=previous.OUT/".scratch"

def predict(dst,work):
    from v168.recover import pairs,examples,fit,torch,WORDS
    from v173.uniform import full
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    trial=json.loads((BASE/"trial.json").read_text())
    history=trial["history"]
    assert history["fit"]["dates"]==[0] and history["lexical_rank_verified"]
    for key,digest in history["inputs"].items():assert s.sha(dst/key)==digest
    assert history["adjustments"]==s.sha(BASE/"adjustments.npz")
    assert history["modifiers_sha256"]==s.sha(WORDS/"train_modifiers.npy")
    assert trial["base_full_sha256"]==s.sha(BASE/"base_full.npy")
    def data(part,day):
        rows=np.load(work/f"provenance/{part}_rows.npy")
        days=np.load(s.PROJECT/"cache/day_train.npy",mmap_mode="r")
        np.testing.assert_array_equal(rows,np.flatnonzero(days==day))
        g=np.load(dst/f"cache/g_{part}.npy")
        starts=np.r_[0,1+np.flatnonzero(np.diff(g))]
        sizes=np.diff(np.r_[starts,len(g)])
        item=np.load(dst/f"cache/item_{part}.npy")
        np.testing.assert_array_equal(item,np.arange(len(g))-np.repeat(starts,sizes))
        b=SimpleNamespace(starts=starts,sizes=sizes,d=SimpleNamespace(name=str(day),rows=rows,item=item,group=g))
        return b,np.load(dst/f"cache/X_{part}.npy",mmap_mode="r")
    b,a=data("train",0)
    net=fit([examples(pairs(b,a))],False)
    sha=hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()
    assert sha==history["fit"]["weights_sha256"]
    b,a=data("test",4)
    offsets,control=full(b,a,net,pairs(b,a))
    with np.load(BASE/"adjustments.npz") as file:
        old=file["specific_0"]
    np.testing.assert_allclose(control,old,atol=1.e-8,rtol=0)
    z=np.load(BASE/"base_full.npy")
    outputs={k:z+offsets[k] for k in NAMES}
    assert all(np.isfinite(x).all() for x in outputs.values())
    return b,dict(v161=z,specific=z+old,**outputs),dict(training=history["fit"],base_full_sha256=trial["base_full_sha256"],
        source=s.sha(s.PROJECT/"v173/uniform.py"),max_delta_vs_v171=float(np.max(abs(control-old))),
        schedule="D0-only recovery network without targets. V161 prior scores from the V171 full embargo replay. Lexical item order checked.")

def evaluate(dst,b,arrays,receipt):
    from evaluate import PreparedNDCG
    from v27.uncertainty import ci
    y=np.load(s.PROJECT/"cache/y_train.npy",mmap_mode="r")[b.d.rows]
    m=PreparedNDCG(b.d.group,b.d.item,y)
    eligible=m.ideal>0
    y_contact=np.maximum.reduceat(y,m.starts)[eligible]==3
    clusters=dst/"gap_scores/clusters.npy"
    assert s.sha(clusters)==json.loads((dst/"shift109/frozen.json").read_text())["cluster_sha256"]
    ids=np.load(clusters)[eligible]
    ref=restore161(dst,restore150(dst,restore146(dst,np.load(dst/"shift118/intermittent.npy",mmap_mode="r"))))[0]
    np.testing.assert_array_equal(s.top_tens(m,arrays["v161"]),ref)
    baseline=np.load(dst/"shift109/plain.npy",mmap_mode="r")[0]
    def evaluate_order(order):
        local=order[eligible]
        hits=np.where(local==s.ENC_PAD,0,y[m.starts[eligible,None]+np.where(local==s.ENC_PAD,0,local)])
        op=(hits==1)@m.discount/m.ideal[eligible]
        co=(hits==3)@m.discount*3./m.ideal[eligible]
        return op+co,op,co,hits
    scores={"blend99":evaluate_order(baseline)}
    for k,x in arrays.items():
        scores[k]=evaluate_order(s.top_tens(m,x))
        np.testing.assert_allclose(m.per_query(x)[eligible],scores[k][0],atol=1.e-15,rtol=0)
    audit=pd.read_csv(previous.OUT/"paired.csv",float_precision="round_trip").query("model=='specific' and stratum=='all' and scenario=='full'")
    for r in audit.itertuples():
        np.testing.assert_allclose(r.ndcg,scores["specific"][0].mean(),atol=1.e-15,rtol=0)
        if r.reference in scores:np.testing.assert_allclose(r.reference_ndcg,scores[r.reference][0].mean(),atol=1.e-15,rtol=0)
    rows=[];actions=[]
    for name in NAMES:
        for ref in ("v161","blend99","specific"):
            right,op,co,g=scores[name];left,x,y0,h=scores[ref]
            for stratum,mask in [("all",np.ones(len(ids),bool)),("contact",y_contact),("no_contact",~y_contact)]:
                d=(right-left)[mask]
                ci0=ci(d,np.ones(len(d)),ids[mask])
                key=dict(scenario="full",stratum=stratum,model=name,reference=ref,n=len(d))
                rows.append(dict(**key,clusters=ci0["clusters"],ndcg=right[mask].mean(),reference_ndcg=left[mask].mean(),
                    delta=d.mean(),low95=ci0["ci95"][0],high95=ci0["ci95"][1],wins=int((d>1.e-14).sum()),losses=int((d< -1.e-14).sum())))
                actions.append(dict(**key,open_delta=(op-x)[mask].mean(),contact_delta=(co-y0)[mask].mean(),
                    open_slots=int((g[mask]==1).sum()-(h[mask]==1).sum()),contact_slots=int((g[mask]==3).sum()-(h[mask]==3).sum())))
                np.testing.assert_allclose(d,(op-x+co-y0)[mask],atol=1.e-15,rtol=0)
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/"full.csv",index=False)
    pd.DataFrame(actions).to_csv(OUT/"full_actions.csv",index=False)
    receipt.update(verified_v161_top10=True,selected_for_masks=list(frame.query("stratum=='all' and reference=='v161' and delta>0").model))
    s.write_json(OUT/"full_audit.json",receipt)
    print(frame.query("stratum=='all'").to_string(index=False),flush=True)
    print(pd.DataFrame(actions).query("stratum=='all' and reference=='v161'").to_string(index=False),flush=True)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--isolated",type=Path,default=Path("/tmp/scoring98"))
    cli.add_argument("--work",type=Path,default=Path("/tmp/gap98"))
    args=cli.parse_args();dst=args.isolated.resolve();work=args.work.resolve()
    assert dst!=s.PROJECT and (dst/".isolated98").read_text()==str(work)
    OUT.mkdir(exist_ok=True,parents=True)
    evaluate(dst,*predict(dst,work))

if __name__=="__main__":main()
