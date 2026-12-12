"""D0→D4 replay of the lexical control-anchor contrast with prior-view masking."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
from v168 import gap as predecessor
from v168.gap import s,np,pd,previous,replay_directory,text_delta,columns,restore142,restore146,restore150,restore161

NAMES=("specific","positive","recent")
OUT=s.PROJECT/"results_v171/gap"

def validate(dst,scratch,work):
    from v168.recover import pairs,examples,fit,transfers,torch,WORDS
    from v161.vintage import changes as vintage
    from v171.contrast import contrast
    prior=predecessor.OUT/".scratch"
    previous_info=json.loads((prior/"history.json").read_text())
    assert previous_info["fit"]["dates"]==[0]
    assert previous_info["adjustments"]==s.sha(prior/"adjustments.npz")
    assert previous_info["modifiers_sha256"]==s.sha(WORDS/"train_modifiers.npy")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    def read(part,day):
        rows=np.load(work/f"provenance/{part}_rows.npy")
        days=np.load(s.PROJECT/"cache/day_train.npy",mmap_mode="r")
        np.testing.assert_array_equal(rows,np.flatnonzero(days==day))
        group=np.load(dst/f"cache/g_{part}.npy")
        starts=np.r_[0,1+np.flatnonzero(np.diff(group))]
        assert len(group)==len(rows)
        item=np.load(dst/f"cache/item_{part}.npy")
        np.testing.assert_array_equal(item,np.arange(len(group))-np.repeat(starts,np.diff(np.r_[starts,len(group)])))
        np.testing.assert_array_equal(item,np.load(s.PROJECT/"cache/item_train.npy",mmap_mode="r")[rows])
        b=SimpleNamespace(starts=starts,sizes=np.diff(np.r_[starts,len(group)]),d=SimpleNamespace(name=str(day),rows=rows,item=item,group=group))
        a=np.load(dst/f"cache/X_{part}.npy",mmap_mode="r")
        assert np.all(np.load(dst/f"cache/day_{part}.npy")==day)
        return b,a
    b0,a0=read("train",0)
    set0=pairs(b0,a0)
    net=fit([examples(set0)],False)
    info=dict(dates=[0],rows=len(a0),pairs=len(set0.row),multi=int((set0.total>1).sum()),
        slates=int(np.unique(set0.slate[set0.total>1]).size),parameters=sum(p.numel() for p in net.parameters()),
        weights_sha256=hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest())
    assert previous_info["fit"]==info
    print("Fitted from D0 prior views",info,flush=True)
    del set0,b0,a0
    b,a=read("test",4)
    arrays={};counts={}
    with np.load(prior/"adjustments.npz") as frozen:
        for cut in s.CUTS:
            x=a.copy()
            hidden=(x[:,8]>0)&(x[:,10]<cut)
            x[hidden,8]=0
            np.testing.assert_array_equal(vintage(x)["repeated"],frozen[f"repeated_{cut}"]/100.)
            arrays[f"repeated_{cut}"]=frozen[f"repeated_{cut}"]
            data=pairs(b,x)
            assert (x[data.source,8]>0).all() and not hidden[data.source].any()
            counts[str(cut)]=dict(anchors=len(data.length),pairs=len(data.row))
            for k,delta in zip(("affinity","recent"),transfers(net,x,data)):
                np.testing.assert_array_equal(delta,frozen[f"{k}_{cut}"])
            offsets=contrast(b,x,net,data)
            assert tuple(offsets)==NAMES
            np.testing.assert_array_equal(offsets["positive"],np.maximum(0.,offsets["specific"]))
            for k,delta in offsets.items():
                assert np.all(np.isfinite(delta)) and not delta[x[:,8]>0].any()
                assert np.max(np.abs(delta))<=.09*1.25
                if k=="recent" and cut>=48:assert not delta.any()
                arrays[f"{k}_{cut}"]=delta
                counts[str(cut)][k]=int((delta!=0).sum())
            print("Censored pairs",cut,counts[str(cut)],flush=True)
    file=scratch/"adjustments.npz"
    np.savez_compressed(file,**arrays)
    receipt=dict(fit=info,lexical_rank_verified=True,verified_v168_weights=True,verified_v168_transfers=10,prediction_days=[4],counts=counts,modifiers_sha256=s.sha(WORDS/"train_modifiers.npy"),
        inputs={name:s.sha(dst/name) for name in ("cache/X_train.npy","cache/g_train.npy","cache/X_test.npy","cache/g_test.npy","shift161/adjustments.npz")},
        source={name:s.sha(s.PROJECT/name) for name in ("v161/vintage.py","v168/recover.py","v31/intent.py","v171/contrast.py")},adjustments=s.sha(file))
    s.write_json(scratch/"history.json",receipt)

def freeze(dst,scratch,work):
    from v27 import uncertainty as u
    from v20 import recent
    from v118.trajectory import keys
    from v118.skip import adjustment
    path150=dst/"shift150"
    check=json.loads((path150/"validated.json").read_text())
    history=json.loads((scratch/"history.json").read_text())
    assert history["prediction_days"]==[4] and history["fit"]["dates"]==[0]
    for key,digest in history["source"].items():assert s.sha(s.PROJECT/key)==digest
    for key,digest in history["inputs"].items():assert s.sha(dst/key)==digest
    assert s.sha(scratch/"adjustments.npz")==history["adjustments"]
    with np.load(scratch/"adjustments.npz") as file:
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
                assert i==0 and v161.shape==(646811,) and np.isfinite(v161).all()
                np.save(scratch/"baseline.tmp.npy",v161)
                (scratch/"baseline.tmp.npy").replace(scratch/"base_full.npy")
                print("V161 D4 full scores ready",s.sha(scratch/"base_full.npy"),flush=True)
            # Pair features depend on the visible portion of pre-impression item
            # history, not on the sampled links to preceding same-day slates.
            result={k:terms[f"{k}_{cut}"] for k in NAMES}
            np.testing.assert_array_equal(terms[f"repeated_{cut}"]!=0,
                (x[:,8]>1)&(x[:,10]>=0)&(24.*x[:,2].astype(float)-3.-x[:,10]>2160.))
            if rep<0:
                np.testing.assert_array_equal(h,adjustment(b,a))
                np.testing.assert_array_equal(a[:,:11],np.load(dst/"cache/X_test.npy",mmap_mode="r")[:,:11])
            if j==0:
                assert len(masks)==rep+1
                assert control["masks"][rep+1]["retention"]==state["retention"]
                state["fixed"]=result
                masks.append(dict(rep=rep,retention=state["retention"],valid_prior=int(state["links"][1].sum()),horizons={}))
            record=dict(hidden=int(hidden.sum()),purpose=int(flags[:,0].sum()),other_licensed=int(flags[:,1].sum()))
            for name in NAMES:
                delta=result[name]
                assert np.isfinite(delta).all() and not delta[x[:,8]>0].any()
                active=np.logical_or.reduceat(delta!=0,b.starts)
                tops[name][i]=rank(encoder,v161+delta)
                np.testing.assert_array_equal(tops[name][i,~active],ref161[i,~active])
                changes=int((state["fixed"][name]!=delta).sum())
                if name=="recent" and cut>=48:np.testing.assert_array_equal(tops[name][i],ref161[i])
                record[name]=dict(affected=int(active.sum()),changed_scores=int((delta!=0).sum()),
                     censoring_changes=changes,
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
    s.write_json(scratch/"trial.json",dict(primary="specific",base_full_sha256=s.sha(scratch/"base_full.npy"),fitted=check,text=lang,intent=text,history=history,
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
    print("V171 specific, positive and recent frozen",flush=True)

def measure(dst,scratch,work):
    receipt=json.loads((scratch/"trial.json").read_text())
    assert receipt["base_full_sha256"]==s.sha(scratch/"base_full.npy")
    with patch.multiple(predecessor,NAMES=NAMES,OUT=OUT):
        predecessor.measure(dst,scratch,work)
    report=json.loads((OUT/"audit.json").read_text())
    report["design"]="V171 specific, positive and recent on V161 repeated. Retrain V168 on D0 prior views only and verify its weights and transfers at every cutoff. Check lexical item order. Subtract the mean centered alignment from up to eight deterministic anchors. Rebuild pairs and controls after masking item views. All 61 control rankings replayed exactly. Historical dates reused."
    s.write_json(OUT/"audit.json",report)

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
    (freeze if args.stage=="freeze" else measure)(dst,scratch,work)

if __name__=="__main__":main()
