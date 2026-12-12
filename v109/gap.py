"""D0-trained V109 veto on V102 in the exact D4 embargo and V99 incomplete-history scenarios."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

from v99 import shift as s
from v99.shift import np,pd

NAME="veto"
OUT=s.PROJECT/"results_v109/gap"

def freeze(dst,scratch,work):
    from v27 import uncertainty as u
    from v20 import recent
    from v6 import tiny
    from v67.vote import swap
    from v102.burst import effects
    from v107.model import SlateNet,predict,torch
    from v108 import signals
    assert u.ROOT==recent.ROOT==dst
    assert Path(signals.__file__).resolve().parent==s.PROJECT/"v108"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run=s.PROJECT/"results_v109/combined"
    if not (run/"day1.pt").exists():
        run=s.PROJECT/"v109/reference/combined"
    weights=run/"day1.pt"
    info=json.loads((run/"day1.json").read_text())
    training=json.loads((run/"training.json").read_text())
    assert training["history"]["day1"]==[0]
    assert info["stage"]=="day1" and info["checkpoint"]==s.sha(weights) and info["rows"]==696351
    for name in ("v107/model.py","v108/signals.py"):
        assert training["sha256"][name]==s.sha(s.PROJECT/name)
    net=SlateNet(73)
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    assert sum(p.numel() for p in net.parameters())==info["parameters"]==80279
    old=dst/"shift102"
    original=json.loads((old/"candidate.json").read_text())
    assert original["sha256"]==s.sha(old/"different.npy")
    ref=np.load(old/"different.npy",mmap_mode="r")
    assert ref.shape==(1+s.MASKS*len(s.CUTS),19084,10)
    prior=json.loads((old/"frozen.json").read_text())
    assert prior["files"]==original["control_top10_sha256"]
    scratch.mkdir(parents=True,exist_ok=True)
    raw=tiny.csv_data(dst/"data/test.csv.gz",None)
    assert len(raw.group)==646811 and np.all(raw.day==4) and len(raw.names)==55
    print("V109 D0 weights and 55 raw D4 coordinates ready",flush=True)
    features=np.empty((len(raw.group),73),dtype=raw.x.dtype)
    features[:,:55]=raw.x
    top=np.zeros_like(ref)
    calls=set();shifts={};masks=[];ridge={}
    last_prior={}
    prior_rows=u.prior_rows
    def track(clock,keep):
        result=prior_rows(clock,keep)
        last_prior.update(links=result,retention=float(keep.mean()))
        return result
    def collect(b,a,encoder,rep,j,base):
        if not ridge:
            assert b.d.y is None
            np.testing.assert_array_equal(raw.group,b.d.group)
            np.testing.assert_array_equal(b.d.rows,np.arange(len(raw.group)))
            pp=[np.load(dst/f"gap_networks/{k}.npy",mmap_mode="r") for k in (20262,67031,67049)]
            change=swap(b,b.v12,[np.mean(pp,axis=0)],1)-b.v12
            swaps=np.add.reduceat((change!=0).astype(int),b.starts)
            assert set(np.unique(swaps))=={0,2}
            ix=np.flatnonzero(np.repeat(swaps>0,b.sizes))
            ridge.update(change=change,swaps=swaps>0,ix=ix,shape=u.array(b,"offer_shape","v2/cache"))
        if j not in shifts:
            x=a.copy()
            x[(x[:,8]>0)&(x[:,10]<s.CUTS[j]),8]=0
            shifts[j]=effects(x,ridge["shape"])["different"]
        if j==0:
            assert len(masks)==rep+1
            prev,valid,lag=last_prior["links"]
            def previous(bb,aa):
                np.testing.assert_array_equal(bb.d.group,b.d.group)
                return prev,valid.copy(),lag
            # Hide only previous exposures. All 73 coordinates keep the supplied pre-show view fields.
            with patch.object(signals,"previous",new=previous):
                names,extra=signals.block("test",b.d.rows,b.d.group,a,ridge["shape"])
            if rep<0:
                check_names,direct=signals.block("test",b.d.rows,b.d.group,a,ridge["shape"])
                assert check_names==names
                np.testing.assert_array_equal(direct,extra)
                ridge["static"]=extra[:,9:].copy()
                ridge["names"]=names
            else:
                np.testing.assert_array_equal(extra[:,9:],ridge["static"])
                assert last_prior["retention"]==prior["replica_history_fraction"][rep]
            features[:,55:]=extra
            data=replace(raw,x=features,names=list(raw.names)+names)
            ix=ridge["ix"]
            gain=np.zeros(len(features),float)
            gain[ix]=predict(net,data,ix).astype(float).prod(axis=1)
            diff=np.add.reduceat(gain*np.sign(ridge["change"]),b.starts)
            veto=(diff<=0)&ridge["swaps"]
            ridge["undo"]=np.repeat(veto,b.sizes)*(-ridge["change"])
            masks.append(dict(rep=rep,retention=last_prior["retention"],vetoes=int(veto.sum()),
                             exact_gain_ties=int(((diff==0)&ridge["swaps"]).sum()),valid_prior=int(valid.sum())))
        i=0 if rep<0 else 1+len(s.CUTS)*rep+j
        assert i not in calls
        calls.add(i)
        v102=base+shifts[j]
        np.testing.assert_array_equal(s.top_tens(encoder,v102),ref[i])
        top[i]=s.top_tens(encoder,v102+ridge["undo"])
        np.testing.assert_array_equal(top[i,~ridge["swaps"]],ref[i,~ridge["swaps"]])
    with patch.object(u,"prior_rows",new=track):
        s.freeze(dst,scratch,work,observer=collect)
    assert calls==set(range(len(top)))
    replay=json.loads((scratch/"frozen.json").read_text())
    for k in prior:
        if k!="peak_freeze_rss_mib":
            assert replay[k]==prior[k],k
    np.save(scratch/"veto.npy",top)
    s.write_json(scratch/"candidate.json",dict(name=NAME,sha256=s.sha(scratch/"veto.npy"),shape=list(top.shape),
        v102_sha256=original["sha256"],verified_v102_rankings=len(calls),control_top10_sha256=replay["files"],
        score_dates=[4],fit_dates=[0],checkpoint=info["checkpoint"],parameters=info["parameters"],
        model_features=73,extra_features=ridge["names"],masks=masks,cutoffs=list(s.CUTS),weights=s.SHARES.tolist(),
        original_swap_queries=int(ridge["swaps"].sum()),inference_rows=int(len(ridge["ix"])),
        full_top10_changes=int((top[0]!=ref[0]).any(axis=1).sum()),
        verified_unmasked_inputs=True,verified_static_extra_features=True))
    print("Verified all 61 V102 top tens, V109 veto predictions frozen",flush=True)

def measure(dst,scratch,work):
    from v27.uncertainty import ci
    receipt=json.loads((scratch/"candidate.json").read_text())
    assert s.sha(scratch/"veto.npy")==receipt["sha256"]
    old=dst/"shift102/different.npy"
    assert s.sha(old)==receipt["v102_sha256"]
    assert receipt["control_top10_sha256"]==json.loads((scratch/"frozen.json").read_text())["files"]
    folder=s.PROJECT/"results_v102/gap"
    if not (folder/"paired.csv").exists():folder=s.PROJECT/"v102/reference/gap"
    prev=pd.read_csv(folder/"paired.csv",dtype={"scenario":str},float_precision="round_trip")
    prev=prev.query("reference=='blend99'").set_index(["scenario","stratum"])
    rep102=pd.read_csv(folder/"replicates.csv",float_precision="round_trip")
    def report(values,original,by_cut,mix,contact,cluster):
        def metrics(file):
            tops=np.load(file,mmap_mode="r")
            full=values(tops[0])
            blocks=np.stack([values(a) for a in tops[1:]]).reshape(s.MASKS,len(s.CUTS),len(full))
            each=blocks.mean(axis=0)
            mixed=np.einsum("s,sq->q",s.SHARES,each)
            reps=np.einsum("s,rsq->rq",s.SHARES,blocks).mean(axis=1)
            np.testing.assert_allclose(reps.mean(),mixed.mean(),atol=1e-14,rtol=0)
            return dict(full=full,test_mix=mixed,**{str(cut):each[j] for j,cut in enumerate(s.CUTS)}),reps
        candidate,rep=metrics(scratch/"veto.npy")
        prior,base=metrics(old)
        np.testing.assert_allclose(base,rep102.different,atol=1e-14,rtol=0)
        rows=[]
        strata=dict(all=np.ones(len(contact),bool),contact=contact,no_contact=~contact)
        for name,values_now in candidate.items():
            for tag,where in strata.items():
                check=prev.loc[(name,tag)]
                for label,ref,expected in [("v102",prior[name],check.ndcg),("blend99",original[:,0],check.reference_ndcg)]:
                    x=values_now[where];y=ref[where];d=x-y
                    np.testing.assert_allclose(y.mean(),expected,atol=1e-14,rtol=0)
                    est=ci(d,np.ones(len(d)),cluster[where])
                    rows.append(dict(scenario=name,stratum=tag,model=NAME,reference=label,n=len(d),clusters=est["clusters"],
                        ndcg=x.mean(),reference_ndcg=y.mean(),delta=est["mean"],low95=est["ci95"][0],high95=est["ci95"][1],
                        wins=int((d>1e-14).sum()),losses=int((d< -1e-14).sum())))
        # Contact-query NDCG also rewards ordinary opens. Isolate changes to contact ranks.
        from evaluate import PreparedNDCG
        subset=np.load(work/"provenance/test_rows.npy")
        y=np.load(s.PROJECT/"cache/y_train.npy",mmap_mode="r")[subset]
        m=PreparedNDCG(np.load(dst/"cache/g_test.npy"),np.load(dst/"cache/item_test.npy"),y)
        active=m.ideal>0
        np.testing.assert_array_equal(np.maximum.reduceat(y,m.starts)[active]==3,contact)
        def relevance(file):
            z=np.load(file,mmap_mode="r")[:,active]
            v=np.where(z==s.ENC_PAD,0,y[m.starts[active,None]+np.where(z==s.ENC_PAD,0,z)])
            np.testing.assert_allclose(v[0]@m.discount/m.ideal[active],values(np.load(file,mmap_mode="r")[0]),rtol=0,atol=5e-16)
            return v
        left=relevance(old)
        right=relevance(scratch/"veto.npy")
        move=(left==3)!=(right==3)
        changed=left[:,contact]!=right[:,contact]
        receipt["contact_rank_audit"]=dict(scenarios=len(move),
            queries_with_contact_position_change_in_any_scenario=int(move.any(axis=(0,2)).sum()),
            contact_queries_with_any_gain_change=int(changed.any(axis=(0,2)).sum()),
            contact_queries_with_any_gain_change_by_rank=changed.any(axis=0).sum(axis=0).tolist(),
            open_replaced_by_zero_at_tenth_in_contact_queries=int(((left[:,contact,9]==1)&(right[:,contact,9]==0)).any(axis=0).sum()))
        receipt.update(eligible=len(cluster),eligible_with_contact=int(contact.sum()),clusters=int(len(np.unique(cluster))),
                       verified_aggregate_controls=True,
                       design="Routed V102 and veto by V109 on full query slates that have a V67 exchange. Prior-row inputs change with the same 12 search masks as V99. All supplied pre-show item flags stay unchanged in the network. Apply V102 censoring separately to later scoring layers only.",
                       intervals="Pointwise 95% Student intervals on paired query NDCG deltas clustered by full-history repeat component. Average masks and cutoffs inside query. Reused historical validation day.")
        OUT.mkdir(parents=True,exist_ok=True)
        summary=pd.DataFrame(rows)
        summary.to_csv(OUT/"paired.csv",index=False)
        pd.DataFrame(dict(replicate=range(s.MASKS),v102=base,veto=rep,delta=rep-base)).to_csv(OUT/"replicates.csv",index=False)
        s.write_json(OUT/"audit.json",receipt)
        print(summary.query("scenario in ['full','test_mix']").to_string(index=False))
    s.measure(dst,scratch,work,OUT,observer=report)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","measure"))
    cli.add_argument("--isolated",type=Path,default=Path("/tmp/scoring98"))
    cli.add_argument("--work",type=Path,default=Path("/tmp/gap98"))
    args=cli.parse_args();dst=args.isolated.resolve();work=args.work.resolve()
    assert dst!=s.PROJECT and (dst/".isolated98").read_text()==str(work)
    sys.path.insert(0,str(dst))
    # Keep the new modules pinned to this checkout, including when re-staging a fresh V98 folder.
    import v107,v108
    for pkg in (v107,v108):
        pkg.__path__=[str(s.PROJECT/pkg.__name__)]
    scratch=dst/"shift109"
    if args.stage=="freeze":
        freeze(dst,scratch,work)
    else:
        measure(dst,scratch,work)

if __name__=="__main__":main()
