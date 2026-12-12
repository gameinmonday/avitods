"""Recheck the V102 non-tied publication effect on the V98 embargo and every V99 mask."""
import argparse
import json
from pathlib import Path
import sys

from v99 import shift as s
from v99.shift import np,pd

NAME="different"
MODEL="routed_81"
OUT=s.PROJECT/"results_v102/gap"

def freeze(dst,scratch,work):
    from v102.burst import effects
    from v27 import uncertainty as u
    previous=dst/"shift99"
    previous_receipt=json.loads((previous/"frozen.json").read_text())
    assert tuple(previous_receipt["branches"])==s.MODELS
    for name,digest in previous_receipt["files"].items():
        assert s.sha(previous/name)==digest
    scratch.mkdir(parents=True,exist_ok=True)
    ci=s.MODELS.index(MODEL)
    plain=np.load(previous/"plain.npy",mmap_mode="r")[ci+1]
    masked=np.load(previous/"masked.npy",mmap_mode="r")[:,:,ci]
    top=np.zeros((1+s.MASKS*len(s.CUTS),*plain.shape),dtype=plain.dtype)
    shifts={};coverage=[];calls=set()
    def collect(b,a,encoder,rep,j,base):
        if j not in shifts:
            x=a.copy()
            hidden=(x[:,8]>0)&(x[:,10]<s.CUTS[j])
            x[hidden,8]=0
            assert int(hidden.sum())==previous_receipt["cut_coverage"][j]["individual_views_hidden"]
            shape=u.array(b,"offer_shape","v2/cache")
            delta=effects(x,shape)[NAME]
            assert np.isfinite(delta).all() and not np.any(delta[shape[:,0]==0])
            shifts[j]=delta
            coverage.append(dict(hours=s.CUTS[j],views_hidden=int(hidden.sum()),items=int((delta!=0).sum()),
                                queries=int(np.logical_or.reduceat(delta!=0,b.starts).sum()),
                                altered_by_censoring=int((delta!=shifts[0]).sum())))
        i=0 if rep<0 else 1+len(s.CUTS)*rep+j
        assert i not in calls
        calls.add(i)
        np.testing.assert_array_equal(s.top_tens(encoder,base),plain if rep<0 else masked[rep,j])
        top[i]=s.top_tens(encoder,base+shifts[j])
    s.freeze(dst,scratch,work,observer=collect)
    assert calls==set(range(len(top)))
    replay=json.loads((scratch/"frozen.json").read_text())
    for k in previous_receipt:
        if k!="peak_freeze_rss_mib":
            assert replay[k]==previous_receipt[k],k
    np.save(scratch/"different.npy",top)
    s.write_json(scratch/"candidate.json",dict(name=NAME,sha256=s.sha(scratch/"different.npy"),
            shape=list(top.shape),coverage=coverage,verified_original_full_and_masked_top10=True,
            verified_v99_scores=replay["full_score_exact"],verified_routing_odds_sha256=replay["routing_odds_sha256"],
            control_top10_sha256=replay["files"],masks=replay["masks"],weights=replay["test_query_weights"],
            seed=replay["same_v81_seed_base"],score_dates=[4],fit_dates=[0]))
    print("Validated all 61 routed top tens against V99 and froze the candidate",flush=True)

def measure(dst,scratch,work):
    from v27.uncertainty import ci
    receipt=json.loads((scratch/"candidate.json").read_text())
    assert receipt["sha256"]==s.sha(scratch/"different.npy")
    assert receipt["control_top10_sha256"]==json.loads((scratch/"frozen.json").read_text())["files"]
    top=np.load(scratch/"different.npy",mmap_mode="r")
    old=pd.read_csv(s.PROJECT/"results_v99/scores.csv",dtype={"scenario":str}).set_index(["scenario","stratum","model"])
    replicates=pd.read_csv(s.PROJECT/"results_v99/replicates.csv",float_precision="round_trip")
    idx=1+s.MODELS.index(MODEL)
    def report(values,original,by_cut,mix,contact,cluster):
        f=values(top[0])
        blocks=np.array([values(a) for a in top[1:]]).reshape(s.MASKS,len(s.CUTS),len(f))
        each=blocks.mean(axis=0)
        mixed=np.einsum("s,sq->q",s.SHARES,each)
        reps=np.einsum("s,rsq->rq",s.SHARES,blocks).mean(axis=1)
        np.testing.assert_allclose(reps.mean(),mixed.mean(),atol=1e-14,rtol=0)
        rows=[]
        def append(name,candidate,control):
            for stratum,where in (("all",np.ones(len(contact),bool)),("contact",contact),("no_contact",~contact)):
                for k in [MODEL,"blend99"]:
                    ref=control[where,idx if k==MODEL else 0]
                    np.testing.assert_allclose(ref.mean(),old.loc[(name,stratum,k),"ndcg"],atol=1e-14,rtol=0)
                    d=candidate[where]-ref
                    summary=ci(d,np.ones(len(ref)),cluster[where])
                    rows.append(dict(scenario=name,stratum=stratum,model=NAME,reference=k,n=len(d),clusters=summary["clusters"],
                        ndcg=candidate[where].mean(),reference_ndcg=ref.mean(),delta=summary["mean"],
                        low95=summary["ci95"][0],high95=summary["ci95"][1],wins=int((d>1e-14).sum()),losses=int((d< -1e-14).sum())))
        append("full",f,original)
        for j,cut in enumerate(s.CUTS):
            append(str(cut),each[j],by_cut[j])
        append("test_mix",mixed,mix)
        receipt.update(eligible=len(cluster),eligible_with_contact=int(contact.sum()),clusters=int(len(np.unique(cluster))),
                       verified_against_v99_all_summary_controls=True,
                       design="V102 different at each horizon. Suppress equal-age observations; halve penalties only for item views still visible after censoring. Full history and identical V99 prior search masks. Reuse of historical days makes this an exploratory comparison.",
                       intervals="Pointwise 95% Student intervals on paired NDCG deltas grouped by full-history repeat component. Repeated masks and cutoffs are averaged inside each query.")
        OUT.mkdir(parents=True,exist_ok=True)
        summary=pd.DataFrame(rows)
        summary.to_csv(OUT/"paired.csv",index=False)
        paired=replicates[["replicate",MODEL]].copy()
        paired[NAME]=reps
        paired["delta"]=reps-paired[MODEL]
        paired.to_csv(OUT/"replicates.csv",index=False)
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
    scratch=dst/"shift102"
    if args.stage=="freeze":
        freeze(dst,scratch,work)
    else:
        measure(dst,scratch,work)

if __name__=="__main__":main()
