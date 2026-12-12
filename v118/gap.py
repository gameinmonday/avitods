"""V118 intermittent matches on the D0→D4 interval and the frozen V109 stress masks."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch
from v99 import shift as s
from v99.shift import np,pd
from v109 import gap as previous

NAME="intermittent"
OUT=s.PROJECT/"results_v118/gap"

def freeze(dst,scratch,work):
    from v27 import uncertainty as u
    from v20 import recent
    from v114 import ablate
    # The trajectory source digest refers to the current checkout, not the old V98 sandbox.
    with patch.object(ablate,"ROOT",s.PROJECT):
        from v118.chain import corrections
    from v118 import trajectory as chain
    from v118.skip import adjustment
    assert u.ROOT==recent.ROOT==dst
    old=dst/"shift109"
    control=json.loads((old/"candidate.json").read_text())
    assert control["sha256"]==s.sha(old/"veto.npy")
    prior=json.loads((old/"frozen.json").read_text())
    ref=np.load(old/"veto.npy",mmap_mode="r")
    assert ref.shape==(1+s.MASKS*len(s.CUTS),19084,10)
    scratch.mkdir(parents=True,exist_ok=True)
    # Query equality is computed by history but does not affect the correction.
    cache=scratch/"nn_cache"
    cache.mkdir(exist_ok=True)
    phrase=pd.read_csv(dst/"data/test.csv.gz",usecols=["query"],dtype=str,keep_default_na=False)["query"]
    np.save(cache/"test_query.npy",pd.factorize(phrase,sort=False)[0])
    del phrase
    tops=np.zeros_like(ref)
    calls=set();masks=[]
    original_freeze=s.freeze
    original_previous=u.prior_rows
    rank=s.top_tens
    state={}
    def track(clock,keep):
        result=original_previous(clock,keep)
        state.update(links=result,retention=float(keep.mean()))
        return result
    def forward(dst,scratch,work,observer):
        # V109's observer first validates V102 then ranks its veto. Capture those scores
        # only inside the observer and compare all 61 resulting controls bit for bit.
        def collect(b,a,encoder,rep,j,base):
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
            if j==0:
                assert len(masks)==rep+1
                assert control["masks"][rep+1]["retention"]==state["retention"]
                with patch.object(chain,"ROOT",scratch):
                    links=chain.history(b,a,prior=state["links"])
                    delta=corrections(a,links)[NAME]
                    if rep<0:
                        direct=chain.history(b,a)
                        np.testing.assert_array_equal(links["state"],direct["state"])
                        np.testing.assert_array_equal(delta,corrections(a,direct)[NAME])
                state["fixed"]=delta
                if rep<0:state["items"]=chain.keys("test")[b.d.rows]
                active=np.logical_or.reduceat(delta!=0,b.starts)
                masks.append(dict(rep=rep,retention=state["retention"],valid_prior=int(state["links"][1].sum()),
                             affected=int(active.sum()),changed_scores=int((delta!=0).sum()),
                             intermittent_count=int((links["state"]==5).sum())))
            x=a.copy()
            cut=s.CUTS[j]
            hidden=(x[:,8]>0)&(x[:,10]<cut)
            x[hidden,8]=0
            delta=adjustment(b,x,prior=state["links"],item=state["items"])
            if j==0:np.testing.assert_array_equal(delta,state["fixed"])
            active=np.logical_or.reduceat(delta!=0,b.starts)
            masks[-1].setdefault("horizons",{})[str(cut)]=dict(hidden=int(hidden.sum()),affected=int(active.sum()),
              changed_scores=int((delta!=0).sum()),censoring_changes=int((state["fixed"]!=delta).sum()))
            tops[i]=rank(encoder,v109+delta)
            np.testing.assert_array_equal(tops[i,~active],ref[i,~active])
        original_freeze(dst,scratch,work,observer=collect)
    with patch.object(u,"prior_rows",new=track),patch.object(s,"freeze",new=forward):
        previous.freeze(dst,scratch,work)
    assert calls==set(range(len(tops)))
    replay=json.loads((scratch/"frozen.json").read_text())
    for k in prior:
        if k!="peak_freeze_rss_mib":
            assert replay[k]==prior[k],k
    assert json.loads((scratch/"candidate.json").read_text())==control
    np.save(scratch/"intermittent.npy",tops)
    s.write_json(scratch/"trial.json",dict(name=NAME,sha256=s.sha(scratch/"intermittent.npy"),shape=list(tops.shape),
        v109_sha256=control["sha256"],verified_v109_rankings=len(calls),control_top10_sha256=replay["files"],
        score_dates=[4],fit_dates=[0],checkpoint=control["checkpoint"],
        original_swap_queries=control["original_swap_queries"],verified_all_v109_masks=True,
        masks=masks,cutoffs=list(s.CUTS),weights=s.SHARES.tolist(),source_sha256={p:s.sha(s.PROJECT/"v118"/p) for p in ("chain.py","trajectory.py","skip.py")},
        full_top10_changes=int((tops[0]!=ref[0]).any(axis=1).sum()),full_direct_features_verified=True))
    print("Verified all 61 V109 top tens, V118 predictions frozen",flush=True)

def measure(dst,scratch,work):
    from v27.uncertainty import ci
    from evaluate import PreparedNDCG
    receipt=json.loads((scratch/"trial.json").read_text())
    current=scratch/"intermittent.npy"
    old=dst/"shift109/veto.npy"
    assert s.sha(current)==receipt["sha256"] and s.sha(old)==receipt["v109_sha256"]
    assert receipt["control_top10_sha256"]==json.loads((scratch/"frozen.json").read_text())["files"]
    folder=s.PROJECT/"results_v109/gap"
    if not (folder/"paired.csv").exists():folder=s.PROJECT/"v109/reference/gap"
    prev=pd.read_csv(folder/"paired.csv",dtype={"scenario":str},float_precision="round_trip")
    prev=prev.query("reference=='blend99'").set_index(["scenario","stratum"])
    rep109=pd.read_csv(folder/"replicates.csv",float_precision="round_trip")
    def report(values,original,by_cut,mix,contact,cluster):
        # V99 verified every raw key. Check the direct split by target against its exact metric.
        y=np.load(s.PROJECT/"cache/y_train.npy",mmap_mode="r")[np.load(work/"provenance/test_rows.npy")]
        m=PreparedNDCG(np.load(dst/"cache/g_test.npy"),np.load(dst/"cache/item_test.npy"),y)
        active=m.ideal>0
        np.testing.assert_array_equal(np.maximum.reduceat(y,m.starts)[active]==3,contact)
        def split(x):
            f=x[0]
            blocks=x[1:].reshape(s.MASKS,len(s.CUTS),len(f))
            each=blocks.mean(axis=0)
            mixed=np.einsum("s,sq->q",s.SHARES,each)
            reps=np.einsum("s,rsq->rq",s.SHARES,blocks).mean(axis=1)
            np.testing.assert_allclose(reps.mean(),mixed.mean(),atol=1e-14,rtol=0)
            return dict(full=f,test_mix=mixed,**{str(cut):each[j] for j,cut in enumerate(s.CUTS)}),reps
        def metrics(file):
            tops=np.load(file,mmap_mode="r")
            scores=np.stack([values(a) for a in tops])
            z=tops[:,active]
            v=np.where(z==s.ENC_PAD,0,y[m.starts[active,None]+np.where(z==s.ENC_PAD,0,z)])
            np.testing.assert_allclose(v@m.discount/m.ideal[active],scores,rtol=0,atol=6e-16)
            return *split(scores),v
        candidate,rep,right=metrics(current)
        prior,base,left=metrics(old)
        np.testing.assert_allclose(base,rep109.veto,atol=1e-14,rtol=0)
        move=(left==3)!=(right==3)
        changed=left[:,contact]!=right[:,contact]
        receipt["contact_rank_audit"]=dict(scenarios=len(move),
            queries_with_contact_position_change_in_any_scenario=int(move.any(axis=(0,2)).sum()),
            contact_queries_with_any_gain_change=int(changed.any(axis=(0,2)).sum()),
            contact_queries_with_any_gain_change_by_rank=changed.any(axis=0).sum(axis=0).tolist())
        n_contact=(right[0]==3).sum(axis=1)-(left[0]==3).sum(axis=1)
        n_open=(right[0]==1).sum(axis=1)-(left[0]==1).sum(axis=1)
        receipt["full_top10_counts"]=dict(
            queries_gaining_open_slots=int((n_open>0).sum()),queries_losing_open_slots=int((n_open<0).sum()),
            open_slot_delta=int(n_open.sum()),queries_gaining_contact_slots=int((n_contact>0).sum()),
            queries_losing_contact_slots=int((n_contact<0).sum()),contact_slot_delta=int(n_contact.sum()))
        rows=[];actions=[]
        strata=dict(all=np.ones(len(contact),bool),contact=contact,no_contact=~contact)
        z=np.load(scratch/"plain.npy",mmap_mode="r")[0,active]
        blend=np.where(z==s.ENC_PAD,0,y[m.starts[active,None]+np.where(z==s.ENC_PAD,0,z)])
        for label,ref,refgain in [("v109",prior,left),("blend99",dict.fromkeys(prior,original[:,0]),blend)]:
            direct={}
            for target,key in [(1,"open"),(3,"contact")]:
                mask=right==target;oldmask=refgain==target
                diff=mask.astype(float)-oldmask
                direct[key+"_delta"]=split((diff@m.discount)*target/m.ideal[active])[0]
                direct[key+"_in"]=split((mask&~oldmask).sum(axis=2))[0]
                direct[key+"_out"]=split((~mask&oldmask).sum(axis=2))[0]
            for name,now in candidate.items():
                check=prev.loc[(name,"all")]
                np.testing.assert_allclose(direct["contact_delta"][name]+direct["open_delta"][name],now-ref[name],atol=2e-15,rtol=0)
                for tag,where in strata.items():
                    check=prev.loc[(name,tag)]
                    x=now[where];r=ref[name][where];d=x-r
                    np.testing.assert_allclose(r.mean(),check.ndcg if label=="v109" else check.reference_ndcg,atol=1e-14,rtol=0)
                    est=ci(d,np.ones(len(d)),cluster[where])
                    rows.append(dict(scenario=name,stratum=tag,model=NAME,reference=label,n=len(d),clusters=est["clusters"],
                        ndcg=x.mean(),reference_ndcg=r.mean(),delta=est["mean"],low95=est["ci95"][0],high95=est["ci95"][1],
                        wins=int((d>1e-14).sum()),losses=int((d< -1e-14).sum())))
                    effects=dict(scenario=name,stratum=tag,model=NAME,reference=label,n=len(d))
                    for k,v in direct.items():
                        if k.endswith("_delta"):
                            c=ci(v[name][where],np.ones(len(d)),cluster[where])
                            effects.update({k:c["mean"],k+"_low95":c["ci95"][0],k+"_high95":c["ci95"][1]})
                        else:effects[k]=v[name][where].sum()
                    actions.append(effects)
        receipt.update(eligible=len(cluster),eligible_with_contact=int(contact.sum()),clusters=int(len(np.unique(cluster))),
                       verified_aggregate_controls=True,
                       design="Intermittent revisits from the same masked prior pointers used by V109. As in V118 stress, censor item-view counts and rebuild both trajectory links at each horizon. Keep neural inputs as in V109.",
                       direct_effects="NDCG contributions normalized by the same full IDCG. Counts are expected changes in occupied top-10 positions, including moves inside the top ten. Counts averaged over masks before weighting horizons.",
                       intervals="Pointwise 95% paired cluster intervals using the full-history repeat graph, after averaging masks and horizons within query. Reused historical dates.")
        OUT.mkdir(parents=True,exist_ok=True)
        summary=pd.DataFrame(rows);parts=pd.DataFrame(actions)
        summary.to_csv(OUT/"paired.csv",index=False)
        parts.to_csv(OUT/"actions.csv",index=False)
        pd.DataFrame(dict(replicate=range(s.MASKS),v109=base,intermittent=rep,delta=rep-base)).to_csv(OUT/"replicates.csv",index=False)
        s.write_json(OUT/"audit.json",receipt)
        print(summary.query("scenario in ['full','test_mix']").to_string(index=False))
        print(parts.query("scenario in ['full','test_mix'] and stratum=='all'").to_string(index=False))
    s.measure(dst,scratch,work,OUT,observer=report)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","measure"))
    cli.add_argument("--isolated",type=Path,default=Path("/tmp/scoring98"))
    cli.add_argument("--work",type=Path,default=Path("/tmp/gap98"))
    args=cli.parse_args();dst=args.isolated.resolve();work=args.work.resolve()
    assert dst!=s.PROJECT and (dst/".isolated98").read_text()==str(work)
    sys.path.insert(0,str(dst))
    import v107,v108,v109,v118
    for pkg in (v107,v108,v109,v118):
        pkg.__path__=[str(s.PROJECT/pkg.__name__)]
    scratch=dst/"shift118"
    if args.stage=="freeze":
        freeze(dst,scratch,work)
    else:
        measure(dst,scratch,work)

if __name__=="__main__":main()
