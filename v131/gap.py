"""Evaluate three V131 visibility rules in a single V109 D0→D4 incomplete-history replay."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from v118 import gap as benchmark
from v118.gap import s,np,pd,previous

NAMES=("prior","both","stable")
OUT=s.PROJECT/"results_v131/gap"

def freeze(dst,scratch,work):
    from v27 import uncertainty as u
    from v20 import recent
    from v118.trajectory import keys
    from v131.visibility import changes
    assert u.ROOT==recent.ROOT==dst
    old=dst/"shift109"
    control=json.loads((old/"candidate.json").read_text())
    assert control["sha256"]==s.sha(old/"veto.npy")
    prior=json.loads((old/"frozen.json").read_text())
    for file,h in prior["files"].items():assert s.sha(old/file)==h
    ref=np.load(old/"veto.npy",mmap_mode="r")
    assert ref.shape==(1+s.MASKS*len(s.CUTS),19084,10)
    path118=dst/"shift118/intermittent.npy"
    ref118=None
    if path118.exists():
        assert json.loads((path118.parent/"trial.json").read_text())["sha256"]==s.sha(path118)
        ref118=np.load(path118,mmap_mode="r")
    scratch.mkdir(parents=True,exist_ok=True)
    tops={k:np.zeros_like(ref) for k in NAMES}
    calls=set();masks=[];state={}
    original_freeze,original_previous,rank=s.freeze,u.prior_rows,s.top_tens
    def track(clock,keep):
        result=original_previous(clock,keep)
        state.update(links=result,retention=float(keep.mean()))
        return result
    def forward(dst,scratch,work,observer):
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
            result=changes(b,x,pointers=state["links"],item=state["items"])
            if ref118 is not None:np.testing.assert_array_equal(rank(encoder,v109+result["intermittent"]),ref118[i])
            if rep<0:
                direct=changes(b,a)
                for k in result:np.testing.assert_array_equal(result[k],direct[k])
            if j==0:
                assert len(masks)==rep+1
                assert control["masks"][rep+1]["retention"]==state["retention"]
                state["fixed"]=result
                masks.append(dict(rep=rep,retention=state["retention"],valid_prior=int(state["links"][1].sum()),horizons={}))
            record=dict(hidden=int(hidden.sum()))
            for name in NAMES:
                delta=result[name]
                assert np.isfinite(delta).all() and np.all(delta<=0.) and not (delta[x[:,8]>0]!=0).any()
                active=np.logical_or.reduceat(delta!=0,b.starts)
                tops[name][i]=rank(encoder,v109+delta)
                np.testing.assert_array_equal(tops[name][i,~active],ref[i,~active])
                record[name]=dict(affected=int(active.sum()),changed_scores=int((delta!=0).sum()),
                     censoring_changes=int((state["fixed"][name]!=delta).sum()),
                     changed_top10=int(np.any(tops[name][i]!=ref[i],axis=1).sum()))
            masks[-1]["horizons"][str(cut)]=record
        original_freeze(dst,scratch,work,observer=collect)
    # Keep the verified V109 baseline as the sole control copy on disk.
    with TemporaryDirectory(dir=scratch) as tmp:
        trial=Path(tmp)
        with patch.object(u,"prior_rows",new=track),patch.object(s,"freeze",new=forward):
            previous.freeze(dst,trial,work)
        assert calls==set(range(len(ref)))
        replay=json.loads((trial/"frozen.json").read_text())
        for k in prior:
            if k!="peak_freeze_rss_mib":assert replay[k]==prior[k],k
        assert json.loads((trial/"candidate.json").read_text())==control
    files={}
    for name,arr in tops.items():
        np.save(scratch/f"{name}.npy",arr)
        files[name]=s.sha(scratch/f"{name}.npy")
    s.write_json(scratch/"trial.json",dict(primary="prior",files=files,shape=list(ref.shape),
        v109_sha256=control["sha256"],verified_v109_rankings=len(calls),control_top10_sha256=replay["files"],
        verified_v118_rankings=len(calls) if ref118 is not None else 0,
        score_dates=[4],fit_dates=[0],checkpoint=control["checkpoint"],
        original_swap_queries=control["original_swap_queries"],verified_all_v109_masks=True,
        masks=masks,cutoffs=list(s.CUTS),weights=s.SHARES.tolist(),source_sha256={p:s.sha(s.PROJECT/p) for p in ("v131/visibility.py","v118/trajectory.py","v118/skip.py")},
        full_top10_changes={k:int(np.any(arr[0]!=ref[0],axis=1).sum()) for k,arr in tops.items()},
        peak_freeze_rss_mib=replay["peak_freeze_rss_mib"],full_direct_features_verified=True))
    print("V131 all three variants frozen",flush=True)

def measure(dst,scratch,work):
    receipt=json.loads((scratch/"trial.json").read_text())
    assert tuple(receipt["files"])==NAMES and receipt["verified_v109_rankings"]==61
    for k,h in receipt["files"].items():assert s.sha(scratch/f"{k}.npy")==h
    old=dst/"shift109"
    assert receipt["v109_sha256"]==s.sha(old/"veto.npy")
    def compare(*args):
        # All variants share the original label/key checks, controls, masks and V99 metric.
        # Reuse the V118 decomposition for each frozen set of ranks via an isolated input folder.
        def checked(dst,scratch,work,out,observer):return observer(*args)
        tables={k:[] for k in ("paired","actions","replicates")}
        audits={}
        for name in NAMES:
            with TemporaryDirectory(dir=scratch) as tmp:
                folder=Path(tmp)
                (folder/"intermittent.npy").symlink_to(scratch/f"{name}.npy")
                for stem in ("plain.npy","frozen.json"):
                    (folder/stem).symlink_to(old/stem)
                meta=dict(name=name,sha256=receipt["files"][name],v109_sha256=receipt["v109_sha256"],
                          control_top10_sha256=receipt["control_top10_sha256"])
                s.write_json(folder/"trial.json",meta)
                with patch.object(s,"measure",new=checked),patch.object(benchmark,"NAME",name),patch.object(benchmark,"OUT",folder):
                    benchmark.measure(dst,folder,work)
                for table in tables:
                    frame=pd.read_csv(folder/f"{table}.csv",float_precision="round_trip",dtype={"scenario":str})
                    if table=="replicates":
                        frame=frame.rename(columns={"intermittent":"ndcg"})
                        frame.insert(0,"model",name)
                    assert frame.model.eq(name).all()
                    tables[table].append(frame)
                report=json.loads((folder/"audit.json").read_text())
                assert report["verified_aggregate_controls"]
                keys=("eligible","eligible_with_contact","clusters","direct_effects","intervals")
                for key in keys:
                    if key in receipt:assert receipt[key]==report[key]
                    receipt[key]=report[key]
                audits[name]={key:report[key] for key in ("contact_rank_audit","full_top10_counts")}
        receipt.update(by_model=audits,verified_aggregate_controls=True,
            design="V131 visibility versus V109 on D4 after fitting on D0. Recompute both links and visibility under each fixed exposure mask and each item-view horizon. Keep V109 network inputs identical. Primary prior, additional controls both and stable.")
        OUT.mkdir(parents=True,exist_ok=True)
        for table,frames in tables.items():
            df=pd.concat(frames,ignore_index=True)
            if table=="replicates":
                assert len(df)==len(NAMES)*s.MASKS and df.groupby("replicate").v109.nunique().max()==1
            else:
                assert len(df)==len(NAMES)*42 and not df.duplicated(["model","scenario","stratum","reference"]).any()
            df.to_csv(OUT/f"{table}.csv",index=False)
        s.write_json(OUT/"audit.json",receipt)
    s.measure(dst,old,work,OUT,observer=compare)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","measure"))
    cli.add_argument("--isolated",type=Path,default=Path("/tmp/scoring98"))
    cli.add_argument("--work",type=Path,default=Path("/tmp/gap98"))
    args=cli.parse_args();dst=args.isolated.resolve();work=args.work.resolve()
    assert dst!=s.PROJECT and (dst/".isolated98").read_text()==str(work)
    sys.path.insert(0,str(dst))
    import v107,v108,v109,v118,v131
    for pkg in (v107,v108,v109,v118,v131):
        pkg.__path__=[str(s.PROJECT/pkg.__name__)]
    (freeze if args.stage=="freeze" else measure)(dst,dst/"shift131",work)

if __name__=="__main__":main()
