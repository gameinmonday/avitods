"""Replay the D0→D4 V109 rankings with V126 triads under the V99 masks and cutoffs."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch
from v118 import gap as benchmark
from v118.gap import s,np,pd,previous

NAME="triad"
OUT=s.PROJECT/"results_v126/gap"

def freeze(dst,scratch,work):
    from v27 import uncertainty as u
    from v20 import recent
    from v126.fan import features,keys
    assert u.ROOT==recent.ROOT==dst
    old=dst/"shift109"
    control=json.loads((old/"candidate.json").read_text())
    assert control["sha256"]==s.sha(old/"veto.npy")
    prior=json.loads((old/"frozen.json").read_text())
    ref=np.load(old/"veto.npy",mmap_mode="r")
    assert ref.shape==(1+s.MASKS*len(s.CUTS),19084,10)
    scratch.mkdir(parents=True,exist_ok=True)
    tops=np.zeros_like(ref)
    calls=set();masks=[];state={}
    original_freeze,original_previous,rank=s.freeze,u.prior_rows,s.top_tens
    def track(clock,keep):
        result=original_previous(clock,keep)
        state.update(links=result,retention=float(keep.mean()))
        return result
    def forward(dst,scratch,work,observer):
        def collect(b,a,encoder,rep,j,base):
            # Capture the scores used by V109 only during its own two top-ten calls.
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
            if rep<0:
                state["items"]=keys("test")[b.d.rows]
            x=a.copy()
            cut=s.CUTS[j]
            hidden=(x[:,8]>0)&(x[:,10]<cut)
            x[hidden,8]=0
            result=features(b,x,prior=state["links"],item=state["items"])
            delta=result[NAME]
            np.testing.assert_array_equal(result["double"],delta+result["outside"])
            assert np.isfinite(delta).all() and not (delta[x[:,8]>0]!=0).any()
            if rep<0:
                np.testing.assert_array_equal(delta,features(b,a)[NAME])
            active=np.logical_or.reduceat(delta!=0,b.starts)
            if j==0:
                assert len(masks)==rep+1
                assert control["masks"][rep+1]["retention"]==state["retention"]
                state["fixed"]=delta
                masks.append(dict(rep=rep,retention=state["retention"],valid_prior=int(state["links"][1].sum()),
                                  affected=int(active.sum()),changed_scores=int((delta!=0).sum()),horizons={}))
            tops[i]=rank(encoder,v109+delta)
            np.testing.assert_array_equal(tops[i,~active],ref[i,~active])
            masks[-1]["horizons"][str(cut)]=dict(hidden=int(hidden.sum()),affected=int(active.sum()),
              changed_scores=int((delta!=0).sum()),censoring_changes=int((state["fixed"]!=delta).sum()),
              changed_top10=int(np.any(tops[i]!=ref[i],axis=1).sum()))
        original_freeze(dst,scratch,work,observer=collect)
    with patch.object(u,"prior_rows",new=track),patch.object(s,"freeze",new=forward):
        previous.freeze(dst,scratch,work)
    assert calls==set(range(len(tops)))
    replay=json.loads((scratch/"frozen.json").read_text())
    for k in prior:
        if k!="peak_freeze_rss_mib":
            assert replay[k]==prior[k],k
    assert json.loads((scratch/"candidate.json").read_text())==control
    np.save(scratch/"triad.npy",tops)
    s.write_json(scratch/"trial.json",dict(name=NAME,sha256=s.sha(scratch/"triad.npy"),shape=list(tops.shape),
        v109_sha256=control["sha256"],verified_v109_rankings=len(calls),control_top10_sha256=replay["files"],
        score_dates=[4],fit_dates=[0],checkpoint=control["checkpoint"],
        original_swap_queries=control["original_swap_queries"],verified_all_v109_masks=True,
        masks=masks,cutoffs=list(s.CUTS),weights=s.SHARES.tolist(),source_sha256={p:s.sha(s.PROJECT/p) for p in ("v126/fan.py","v118/trajectory.py")},
        full_top10_changes=int((tops[0]!=ref[0]).any(axis=1).sum()),full_direct_features_verified=True))
    print("Verified all 61 V109 top tens, V126 predictions frozen",flush=True)

def measure(dst,scratch,work):
    # V118 uses a fixed local input filename and one fixed replicate column.
    # Reuse its matched query comparisons, direct-gain split and V109 verification.
    alias=scratch/"intermittent.npy"
    if not alias.exists():alias.symlink_to("triad.npy")
    assert alias.samefile(scratch/"triad.npy")
    with patch.object(benchmark,"NAME",NAME),patch.object(benchmark,"OUT",OUT):
        benchmark.measure(dst,scratch,work)
    report=json.loads((OUT/"audit.json").read_text())
    report["design"]="V126 triad versus V109. Rebuild both incoming support sets and the linking edge at each horizon with censored item-view counts, keeping the same earlier exposures and neural inputs as V109."
    assert report["name"]==NAME and report["verified_v109_rankings"]==61
    s.write_json(OUT/"audit.json",report)
    file=OUT/"replicates.csv"
    file.write_text(file.read_text().replace(",intermittent,",",triad,"))

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","measure"))
    cli.add_argument("--isolated",type=Path,default=Path("/tmp/scoring98"))
    cli.add_argument("--work",type=Path,default=Path("/tmp/gap98"))
    args=cli.parse_args();dst=args.isolated.resolve();work=args.work.resolve()
    assert dst!=s.PROJECT and (dst/".isolated98").read_text()==str(work)
    sys.path.insert(0,str(dst))
    import v107,v108,v109,v118,v126
    for pkg in (v107,v108,v109,v118,v126):
        pkg.__path__=[str(s.PROJECT/pkg.__name__)]
    (freeze if args.stage=="freeze" else measure)(dst,dst/"shift126",work)

if __name__=="__main__":main()
