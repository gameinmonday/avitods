"""V178 membership-only contact votes on the original D0→D4 incomplete-history replay."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
from v176 import masked as predecessor
from v176.masked import replay_specific,BASE
from v171.gap import s,np,pd,previous,replay_directory,text_delta,columns,restore142,restore146,restore150,restore161

NAMES=("border","veto","protect")
OUT=s.PROJECT/"results_v178/gap"


def load_rule():
    # The training-time imports resolve V27 et al. against the parent checkout.
    # Keep only the pure scoring function before resolving the isolated graph.
    initial=set(sys.modules)
    with patch.object(sys,"path",list(sys.path)):
        from v178.edge import edge,NAMES as names
    for key in set(sys.modules)-initial:
        if key.partition(".")[0].lstrip("v").isdigit() and key.startswith("v"):
            sys.modules.pop(key,None)
    assert tuple(names)==NAMES
    return edge

def freeze(dst,scratch,work,edge):
    from v27 import uncertainty as u
    from v20 import recent
    from v118.trajectory import keys
    from v118.skip import adjustment
    path150=dst/"shift150"
    check=json.loads((path150/"validated.json").read_text())
    receipt=json.loads((BASE/"trial.json").read_text())
    history=receipt["history"]
    assert s.sha(BASE/"base_full.npy")==receipt["base_full_sha256"]
    base_full=np.load(BASE/"base_full.npy")
    heads=json.loads((OUT/"full_audit.json").read_text())["heads"]
    files=[work/f"gap_networks/{seed}.npy" for seed in (20262,67031,67049)]
    assert {f.name:s.sha(f) for f in files}==heads
    probability=np.stack([np.load(f) for f in files])
    np.testing.assert_allclose(probability.sum(axis=2),1.,atol=2.e-6,rtol=0)
    group=np.load(dst/"cache/g_test.npy")
    item=np.load(dst/"cache/item_test.npy")
    source_ix=np.load(work/"provenance/test_rows.npy")
    np.testing.assert_array_equal(item,np.load(s.PROJECT/"cache/item_train.npy",mmap_mode="r")[source_ix])
    origin_group=np.load(s.PROJECT/"cache/g_train.npy",mmap_mode="r")[source_ix]
    np.testing.assert_array_equal(np.unique(origin_group,return_inverse=True)[1],group)
    assert history["prediction_days"]==[4] and history["fit"]["dates"]==[0]
    for key,digest in history["source"].items():assert s.sha(s.PROJECT/key)==digest
    for key,digest in history["inputs"].items():assert s.sha(dst/key)==digest
    assert s.sha(BASE/"adjustments.npz")==history["adjustments"]
    with np.load(BASE/"adjustments.npz") as file:
        terms={k:file[k] for k in file.files}
    assert check["dates"]==[0] and check["coef"]==[-.30,0.]
    d0=np.array(check["coef"])
    root142=dst/"shift142"
    lang=json.loads((root142/"text.json").read_text())
    assert lang["input_sha256"]==s.sha(dst/"data/test.csv.gz")
    def load(name):
        file=root142/name/"test.npy"
        assert s.sha(file)==lang[name]["sha256"]
        return np.load(file)
    role,code=load("grammar"),load("preposition")
    assert u.ROOT==recent.ROOT==dst
    old=dst/"shift109"
    control=json.loads((old/"candidate.json").read_text())
    assert control["sha256"]==s.sha(old/"veto.npy")
    prior=json.loads((old/"frozen.json").read_text())
    for file,h in prior["files"].items():assert s.sha(old/file)==h
    ref=np.load(old/"veto.npy",mmap_mode="r")
    assert ref.shape==(1+s.MASKS*len(s.CUTS),19084,10)
    path118=dst/"shift118/intermittent.npy"
    assert json.loads((path118.parent/"trial.json").read_text())["sha256"]==s.sha(path118)
    ref118=np.load(path118,mmap_mode="r")
    scratch.mkdir(parents=True,exist_ok=True)
    ref142=restore142(dst,ref118)
    ref146=restore146(dst,ref118)
    ref150=restore150(dst,ref146)
    ref161=restore161(dst,ref150)
    specific=replay_specific(ref161)
    active=np.zeros(ref.shape[:2],bool)
    assert check==json.loads((dst/"shift146/trial.json").read_text())["fitted"]
    text=json.loads((path150/"text.json").read_text())
    assert text["input_sha256"]==lang["input_sha256"]
    for name,digest in text["sources"].items():assert s.sha(s.PROJECT/name)==digest
    for name,key in [("cache/X_test.npy","x_sha256"),("cache/g_test.npy","g_sha256")]:
        assert s.sha(dst/name)==text[key]
    assert s.sha(path150/"offsets.npz")==text["offsets_sha256"]
    with np.load(path150/"offsets.npz") as data:
        offsets={k:data[k] for k in data.files}
    tops={k:np.zeros_like(ref) for k in NAMES}
    calls=set();masks=[];state={}
    original_freeze,original_previous,rank=s.freeze,u.prior_rows,s.top_tens
    def track(clock,keep):
        result=original_previous(clock,keep)
        state.update(links=result,retention=float(keep.mean()))
        return result
    def forward(dst,trial_folder,work,observer):
        def collect(b,a,encoder,rep,j,base):
            # The original observer first validates V102 and then ranks V109.
            vectors=[]
            def save(e,x):
                assert e is encoder
                vectors.append(x)
                return rank(e,x)
            with patch.object(s,"top_tens",new=save):
                observer(b,a,encoder,rep,j,base)
            assert len(vectors)==2
            v109=vectors[-1]
            i=0 if rep<0 else 1+len(s.CUTS)*rep+j
            assert i not in calls
            calls.add(i)
            np.testing.assert_array_equal(rank(encoder,v109),ref[i])
            if rep<0:state["items"]=keys("test")[b.d.rows]
            x=a.copy()
            cut=s.CUTS[j]
            hidden=(x[:,8]>0)&(x[:,10]<cut)
            x[hidden,8]=0
            h=adjustment(b,x,prior=state["links"],item=state["items"])
            v118=v109+h
            np.testing.assert_array_equal(rank(encoder,v118),ref118[i])
            flags=columns(b,x,role,code)
            d=text_delta(b,x,role,code)
            np.testing.assert_array_equal(d["purpose"],-.14*flags[:,0])
            np.testing.assert_array_equal(d["licensed"],-.14*flags.any(axis=1))
            v142=v118+d["purpose"]
            np.testing.assert_array_equal(rank(encoder,v142),ref142[i])
            v146=v142+flags@d0
            np.testing.assert_array_equal(rank(encoder,v146),ref146[i])
            v150=v146+offsets[f"both_{cut}"]/100.
            np.testing.assert_array_equal(rank(encoder,v150),ref150[i])
            v161=v150+terms[f"repeated_{cut}"]/100.
            np.testing.assert_array_equal(rank(encoder,v161),ref161[i])
            if rep<0:
                np.testing.assert_array_equal(v161,base_full)
                np.testing.assert_array_equal(item,np.arange(len(item))-np.repeat(b.starts,b.sizes))
                np.testing.assert_array_equal(group,b.d.group)
                if hasattr(b.d,"item"):np.testing.assert_array_equal(item,b.d.item)
                state["view"]=SimpleNamespace(starts=b.starts,sizes=b.sizes,d=SimpleNamespace(group=group,item=item))
            delta=terms[f"specific_{cut}"]
            proposed=v161+delta
            np.testing.assert_array_equal(rank(encoder,proposed),specific[i])
            assert np.isfinite(delta).all() and not delta[x[:,8]>0].any()
            active[i]=np.logical_or.reduceat(delta!=0,b.starts)
            updated=edge(state["view"],x,v161,proposed,probability)
            assert tuple(updated)==NAMES
            protect=(x[b.starts+ref161[i,:,0],8]>0)
            ordered=np.sort(ref161[i],axis=1)
            membership={}
            for name,score in updated.items():
                tops[name][i]=rank(encoder,score)
                current=tops[name][i]
                np.testing.assert_array_equal(current[~active[i]],ref161[i,~active[i]])
                np.testing.assert_array_equal(current[protect,0],ref161[i,protect,0])
                membership[name]=np.any(np.sort(current,axis=1)!=ordered,axis=1)
            assert not (membership["protect"]&~membership["border"]).any()
            assert not (membership["border"]&~membership["veto"]).any()
            np.testing.assert_array_equal(terms[f"repeated_{cut}"]!=0,
                (x[:,8]>1)&(x[:,10]>=0)&(24.*x[:,2].astype(float)-3.-x[:,10]>2160.))
            if rep<0:
                np.testing.assert_array_equal(h,adjustment(b,a))
                np.testing.assert_array_equal(a[:,:11],np.load(dst/"cache/X_test.npy",mmap_mode="r")[:,:11])
            if j==0:
                assert len(masks)==rep+1
                assert control["masks"][rep+1]["retention"]==state["retention"]
                state["fixed"]=delta
                masks.append(dict(rep=rep,retention=state["retention"],valid_prior=int(state["links"][1].sum()),horizons={}))
            record=dict(hidden=int(hidden.sum()),purpose=int(flags[:,0].sum()),other_licensed=int(flags[:,1].sum()))
            for name in NAMES:
                record[name]=dict(proposed=int(active[i].sum()),proposal_rows=int((delta!=0).sum()),
                     changed_proposals=int((state["fixed"]!=delta).sum()),
                     pinned=int(protect.sum()),changed_membership=int(membership[name].sum()),
                     changed_top10=int(np.any(tops[name][i]!=ref[i],axis=1).sum()),
                     changed_vs_v161=int(np.any(tops[name][i]!=ref161[i],axis=1).sum()))
            masks[-1]["horizons"][str(cut)]=record
        original_freeze(dst,trial_folder,work,observer=collect)
    # Store only rows that differ from the verified V161 control.
    with replay_directory(scratch) as trial:
        with patch.object(u,"prior_rows",new=track),patch.object(s,"freeze",new=forward):
            previous.freeze(dst,trial,work)
        assert calls==set(range(len(ref)))
        replay=json.loads((trial/"frozen.json").read_text())
        for k in prior:
            if k!="peak_freeze_rss_mib":assert replay[k]==prior[k],k
        assert json.loads((trial/"candidate.json").read_text())==control
    files={}
    for name,arr in tops.items():
        slot=np.flatnonzero(np.any(arr!=ref161,axis=2))
        file=scratch/f"{name}.npz"
        np.savez_compressed(file,slots=slot,ranks=arr.reshape(-1,10)[slot])
        files[name]=s.sha(file)
    # For the V176 evaluator, count slates with a proposal. Rejected membership
    # changes can still affect order, hence proposal coverage is common to all rules.
    np.savez_compressed(scratch/"accepted.npz",**{name:active for name in NAMES})
    s.write_json(scratch/"trial.json",dict(primary="border",base_full_sha256=s.sha(BASE/"base_full.npy"),fitted=check,text=lang,intent=text,history=history,
        verified_specific_rankings=len(calls),verified_full_v161_scores=True,specific_sha256=receipt["files"]["specific"],
        selected_sha256=s.sha(scratch/"accepted.npz"),heads=heads,edge_sha256=s.sha(s.PROJECT/"v178/edge.py"),
        verified_v161_rankings=len(calls),v161_sha256=s.sha(dst/"shift161/repeated.npz"),
        verified_v150_rankings=len(calls),v150_sha256=s.sha(path150/"both.npz"),
        verified_v142_rankings=len(calls),verified_v146_rankings=len(calls),
        v146_sha256=s.sha(dst/"shift146/separate.npz"),
        v142_sha256=s.sha(root142/"purpose.npz"),files=files,shape=list(ref.shape),
        v118_sha256=s.sha(path118),
        v109_sha256=control["sha256"],verified_v109_rankings=len(calls),control_top10_sha256=replay["files"],
        verified_v118_rankings=len(calls),
        score_dates=[4],fit_dates=[0],checkpoint=control["checkpoint"],
        original_swap_queries=control["original_swap_queries"],verified_all_v109_masks=True,
        masks=masks,cutoffs=list(s.CUTS),weights=s.SHARES.tolist(),source_sha256={p:s.sha(s.PROJECT/p) for p in ("v142/add.py","v146/fit.py","v146/baseline.py","v118/trajectory.py","v118/skip.py")},
        full_top10_changes={k:int(np.any(arr[0]!=ref[0],axis=1).sum()) for k,arr in tops.items()},
        peak_freeze_rss_mib=replay["peak_freeze_rss_mib"],full_direct_features_verified=True))
    print("V178 edge rankings frozen",flush=True)

def measure(dst,scratch,work):
    # Reuse the independent rank, gain, label and historical full-run checks.
    write=s.write_json
    def report(path,receipt):
        if path==OUT/"audit.json":
            receipt["design"]=("V178 membership vote on V171 specific relative to V161. "
                "Each mask recomputes the baseline and each cutoff censors view history "
                "before the pin check. Three D0 probability heads vote on membership only. "
                "Historical dates reused.")
            receipt["coverage_note"]=("All coverage and correction fields count proposed "
                "score offsets before pinning and membership votes. A rejected membership "
                "change can still reorder the top ten. Movements and gains use final ranks.")
        write(path,receipt)
    with patch.multiple(predecessor,NAMES=NAMES,OUT=OUT),patch.object(s,"write_json",report):
        predecessor.measure(dst,scratch,work)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","measure"))
    cli.add_argument("--isolated",type=Path,default=Path("/tmp/scoring98"))
    cli.add_argument("--work",type=Path,default=Path("/tmp/gap98"))
    args=cli.parse_args();dst=args.isolated.resolve();work=args.work.resolve()
    assert dst!=s.PROJECT and (dst/".isolated98").read_text()==str(work)
    scratch=OUT/".scratch";scratch.mkdir(exist_ok=True,parents=True)
    if args.stage=="freeze":edge=load_rule()
    sys.path.insert(0,str(dst))
    import v107,v108,v109,v118
    for pkg in (v107,v108,v109,v118):
        pkg.__path__=[str(s.PROJECT/pkg.__name__)]
    if args.stage=="freeze":return freeze(dst,scratch,work,edge)
    measure(dst,scratch,work)

if __name__=="__main__":main()
