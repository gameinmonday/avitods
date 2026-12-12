"""D0-only seven-seed V169 transfer on D4, using the V168 matched-history replay."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
from v168 import gap as predecessor
from v168.gap import s,np,pd

NAMES=("average","short","fade")
OUT=s.PROJECT/"results_v169/gap"

def validate(dst,scratch,work):
    from v169.seeds import SEEDS,r,fit,pairs,examples,transfers,torch
    from v161.vintage import changes as vintage
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path=predecessor.OUT/".scratch"
    previous=json.loads((path/"history.json").read_text())
    assert previous["fit"]["dates"]==[0]
    for key,digest in previous["inputs"].items():assert s.sha(dst/key)==digest
    for key,digest in previous["source"].items():assert s.sha(s.PROJECT/key)==digest
    assert previous["modifiers_sha256"]==s.sha(r.WORDS/"train_modifiers.npy")
    assert previous["adjustments"]==s.sha(path/"adjustments.npz")
    def read(part,day):
        rows=np.load(work/f"provenance/{part}_rows.npy")
        days=np.load(s.PROJECT/"cache/day_train.npy",mmap_mode="r")
        np.testing.assert_array_equal(rows,np.flatnonzero(days==day))
        group=np.load(dst/f"cache/g_{part}.npy")
        starts=np.r_[0,1+np.flatnonzero(np.diff(group))]
        assert len(group)==len(rows)
        b=SimpleNamespace(starts=starts,sizes=np.diff(np.r_[starts,len(group)]),d=SimpleNamespace(name=str(day),rows=rows))
        a=np.load(dst/f"cache/X_{part}.npy",mmap_mode="r")
        assert np.all(np.load(dst/f"cache/day_{part}.npy")==day)
        return b,a
    b0,a0=read("train",0)
    train=pairs(b0,a0)
    history=[examples(train)]
    nets=[];hashes=[]
    assert len(SEEDS)==len(set(SEEDS))==7 and SEEDS[0]==r.SPEC["seed"]
    for seed in SEEDS:
        with patch.dict(r.SPEC,dict(seed=seed)):net=fit(history,False)
        hashes.append(hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest())
        nets.append(net)
    expected=previous["fit"]
    assert expected["weights_sha256"]==hashes[0] and len(set(hashes))==7
    assert expected["slates"]==len(np.unique(train.slate[train.total>1]))
    assert expected["pairs"]==len(train.row)
    info=dict(dates=[0],rows=len(a0),pairs=len(train.row),multi=int((train.total>1).sum()),
        slates=expected["slates"],parameters_per_network=sum(p.numel() for p in nets[0].parameters()),
        seeds=SEEDS,weights_sha256=hashes,verified_first_weights=True)
    print("Fitted seven seeds from D0 prior views",info,flush=True)
    del train,history,b0,a0
    b,a=read("test",4)
    arrays={};counts={}
    with np.load(path/"adjustments.npz") as frozen:
        for cut in s.CUTS:
            x=a.copy()
            hidden=(x[:,8]>0)&(x[:,10]<cut)
            x[hidden,8]=0
            np.testing.assert_array_equal(vintage(x)["repeated"],frozen[f"repeated_{cut}"]/100.)
            arrays[f"repeated_{cut}"]=frozen[f"repeated_{cut}"]
            data=pairs(b,x)
            assert (x[data.source,8]>0).all() and not hidden[data.source].any()
            counts[str(cut)]=dict(anchors=len(data.length),pairs=len(data.row))
            left,right=zip(*(transfers(net,x,data) for net in nets))
            np.testing.assert_array_equal(left[0],frozen[f"affinity_{cut}"])
            np.testing.assert_array_equal(right[0],frozen[f"recent_{cut}"])
            counts[str(cut)]["first_seed_matched"]=True
            full=np.stack(left).mean(axis=0)
            short=np.stack(right).mean(axis=0)
            fade=.5*(full+short)
            for name,delta in zip(NAMES,(full,short,fade)):
                assert np.isfinite(delta).all() and not delta[x[:,8]>0].any()
                assert np.max(np.abs(delta))<=.09*1.25+1.e-15
                if name=="short" and cut>=48:assert not delta.any()
                arrays[f"{name}_{cut}"]=delta
                counts[str(cut)][name]=int((delta!=0).sum())
            print("Censored pairs",cut,counts[str(cut)],flush=True)
    file=scratch/"adjustments.npz"
    np.savez_compressed(file,**arrays)
    receipt=dict(fit=info,prediction_days=[4],counts=counts,modifiers_sha256=previous["modifiers_sha256"],
        inputs=previous["inputs"],source={**previous["source"],"v169/seeds.py":s.sha(s.PROJECT/"v169/seeds.py")},
        adjustments=s.sha(file),v168_adjustments=previous["adjustments"])
    s.write_json(scratch/"history.json",receipt)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("validate","freeze","measure"))
    cli.add_argument("--isolated",type=Path,default=Path("/tmp/scoring98"))
    cli.add_argument("--work",type=Path,default=Path("/tmp/gap98"))
    args=cli.parse_args();dst=args.isolated.resolve();work=args.work.resolve()
    assert dst!=s.PROJECT and (dst/".isolated98").read_text()==str(work)
    scratch=OUT/".scratch";scratch.mkdir(exist_ok=True,parents=True)
    if args.stage=="validate":return validate(dst,scratch,work)
    sys.path.insert(0,str(dst))
    import v107,v108,v109,v118
    for pkg in (v107,v108,v109,v118):
        pkg.__path__=[str(s.PROJECT/pkg.__name__)]
    with patch.multiple(predecessor,NAMES=NAMES,OUT=OUT):
        if args.stage=="freeze":
            predecessor.freeze(dst,scratch,work)
            receipt=json.loads((scratch/"trial.json").read_text())
            receipt["primary"]="average"
            assert all(record["horizons"][str(cut)]["short"]["changed_vs_v161"]==0
                for record in receipt["masks"][1:] for cut in s.CUTS if cut>=48)
            s.write_json(scratch/"trial.json",receipt)
            return
        predecessor.measure(dst,scratch,work)
        report=json.loads((OUT/"audit.json").read_text())
        assert report["primary"]=="average"
        report["design"]="V169 average, short and fade applied to V161 repeated. Train seven pair networks on D0 historical views without contest labels. Compare first-seed weights and all D4 score adjustments to V168. Recompute pairs after each of five history cutoffs. Replay the 61 original masked and complete-history controls. Historical dates reused."
        s.write_json(OUT/"audit.json",report)
        effects=pd.read_csv(OUT/"mask_effects.csv")
        assert (effects.loc[(effects.model=="short")&(effects.cutoff>=48),"changed_top10"]==0).all()
        assert len(effects)==61*len(NAMES)

if __name__=="__main__":main()
