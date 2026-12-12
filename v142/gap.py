"""D0→D4 embargo controls for V118 plus grammar, including matched contact and open effects."""
import argparse
from contextlib import contextmanager
import os
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from v118.gap import s,np,pd,previous
from v142.add import text_delta,NAMES

OUT=s.PROJECT/"results_v142/gap"

def language(dst,scratch,work):
    from v134 import grammar as role
    from v140 import preposition as code
    assert "target" not in pd.read_csv(dst/"data/test.csv.gz",nrows=0).columns
    ix=np.load(work/"provenance/test_rows.npy")
    assert len(ix)==646811 and np.all(np.load(dst/"cache/day_test.npy")==4)
    # Run original preprocessing on an unlabelled D4 file. Use the full-cache row map only to check equality.
    with patch.object(role,"OUT",scratch/"grammar"),patch.object(role,"ROOT",dst):
        role.traits("test")
        with patch.object(code,"OLD",role.OUT),patch.object(code,"OUT",scratch/"preposition"),patch.object(code,"ROOT",dst):
            code.traits("test")
    info={}
    for label,path in [("grammar",role.OUT),("preposition",code.OUT)]:
        file=scratch/label/"test.npy";data=np.load(file)
        archive=path/"train.npy"
        if archive.exists():np.testing.assert_array_equal(data,np.load(archive,mmap_mode="r")[ix])
        info[label]=dict(verified_historical_cache=archive.exists(),sha256=s.sha(file),counts=np.bincount(data).tolist())
    info["lexicon"]=role.SPEC["lexicon"]
    info["input_sha256"]=s.sha(dst/"data/test.csv.gz")
    s.write_json(scratch/"text.json",info)
    print("D4 grammar regenerated and checked",info,flush=True)

@contextmanager
def replay_directory(scratch):
    # Verify all V109 rankings from scratch without retaining the large duplicate arrays.
    handles=[]
    with TemporaryDirectory(dir=scratch) as tmp:
        trial=Path(tmp)
        try:
            if hasattr(os,"memfd_create") and Path("/proc/self/fd").is_dir():
                for name in ("plain.npy","masked.npy","veto.npy"):
                    fd=os.memfd_create(name)
                    handles.append(fd)
                    (trial/name).symlink_to(f"/proc/self/fd/{fd}")
            yield trial
        finally:
            for fd in handles:os.close(fd)

def freeze(dst,scratch,work):
    from v27 import uncertainty as u
    from v20 import recent
    from v118.trajectory import keys
    from v118.skip import adjustment
    from v134 import grammar
    from v140 import preposition
    lang=json.loads((scratch/"text.json").read_text())
    assert lang["input_sha256"]==s.sha(dst/"data/test.csv.gz")
    def load(name):
        file=scratch/name/"test.npy"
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
            result=text_delta(b,x,role,code)
            if rep<0:
                np.testing.assert_array_equal(h,adjustment(b,a))
            if rep<=0:
                # Check the independent V134 and V140 implementations at every horizon.
                with patch.object(grammar,"OUT",scratch/"grammar"),patch.object(preposition,"OLD",scratch/"grammar"),patch.object(preposition,"OUT",scratch/"preposition"):
                    other=preposition.changes(b,x,"test")
                    np.testing.assert_array_equal(result["strict"],grammar.changes(b,x,"test")["strict"])
                    for k in ("licensed","purpose"):np.testing.assert_array_equal(result[k],other[k])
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
                tops[name][i]=rank(encoder,v118+delta)
                np.testing.assert_array_equal(tops[name][i,~active],ref118[i,~active])
                record[name]=dict(affected=int(active.sum()),changed_scores=int((delta!=0).sum()),
                     censoring_changes=int((state["fixed"][name]!=delta).sum()),
                     changed_top10=int(np.any(tops[name][i]!=ref[i],axis=1).sum()),
                     changed_vs_v118=int(np.any(tops[name][i]!=ref118[i],axis=1).sum()))
            masks[-1]["horizons"][str(cut)]=record
        original_freeze(dst,trial_folder,work,observer=collect)
    # Keep the verified V109 baseline as the sole control copy on disk.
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
        slot=np.flatnonzero(np.any(arr!=ref118,axis=2))
        file=scratch/f"{name}.npz"
        np.savez_compressed(file,slots=slot,ranks=arr.reshape(-1,10)[slot])
        files[name]=s.sha(file)
    s.write_json(scratch/"trial.json",dict(primary="licensed",selected="purpose",text=lang,files=files,shape=list(ref.shape),
        v118_sha256=s.sha(path118),
        v109_sha256=control["sha256"],verified_v109_rankings=len(calls),control_top10_sha256=replay["files"],
        verified_v118_rankings=len(calls),
        score_dates=[4],fit_dates=[0],checkpoint=control["checkpoint"],
        original_swap_queries=control["original_swap_queries"],verified_all_v109_masks=True,
        masks=masks,cutoffs=list(s.CUTS),weights=s.SHARES.tolist(),source_sha256={p:s.sha(s.PROJECT/p) for p in ("v142/add.py","v140/preposition.py","v134/grammar.py","v118/trajectory.py","v118/skip.py")},
        full_top10_changes={k:int(np.any(arr[0]!=ref[0],axis=1).sum()) for k,arr in tops.items()},
        peak_freeze_rss_mib=replay["peak_freeze_rss_mib"],full_direct_features_verified=True))
    print("V142 all three variants frozen",flush=True)

def measure(dst,scratch,work):
    from evaluate import PreparedNDCG
    from v27.uncertainty import ci
    receipt=json.loads((scratch/"trial.json").read_text())
    assert tuple(receipt["files"])==tuple(NAMES) and receipt["verified_v109_rankings"]==receipt["verified_v118_rankings"]==61
    for k,h in receipt["files"].items():assert s.sha(scratch/f"{k}.npz")==h
    check=s.PROJECT/"results_v142/combined/coverage_4.json"
    if not check.exists():check=s.PROJECT/"v142/reference/combined/coverage_4.json"
    if check.exists():
        initial=receipt["masks"][0]["horizons"]["0"]
        for name,expected in json.loads(check.read_text()).items():
            assert initial[name]["changed_scores"]==expected["rows"]
            assert initial[name]["affected"]==expected["queries"]
        receipt["historical_d4_coverage_verified"]=True
    old=dst/"shift109";control118=dst/"shift118/intermittent.npy"
    assert receipt["v109_sha256"]==s.sha(old/"veto.npy") and receipt["v118_sha256"]==s.sha(control118)
    assert receipt["control_top10_sha256"]==json.loads((old/"frozen.json").read_text())["files"]
    def compare(values,original,by_cut,mix,contact,cluster):
        # The V99 evaluator verifies row keys and outcomes before this callback.
        y=np.load(s.PROJECT/"cache/y_train.npy",mmap_mode="r")[np.load(work/"provenance/test_rows.npy")]
        m=PreparedNDCG(np.load(dst/"cache/g_test.npy"),np.load(dst/"cache/item_test.npy"),y)
        eligible=m.ideal>0
        np.testing.assert_array_equal(np.maximum.reduceat(y,m.starts)[eligible]==3,contact)
        def split(x):
            full=x[0]
            masks=x[1:].reshape(s.MASKS,len(s.CUTS),len(full))
            each=masks.mean(axis=0)
            mixed=np.einsum("s,sq->q",s.SHARES,each)
            per_mask=np.einsum("s,rsq->rq",s.SHARES,masks).mean(axis=1)
            np.testing.assert_allclose(per_mask.mean(),mixed.mean(),atol=1e-14,rtol=0)
            return dict(full=full,test_mix=mixed,**{str(t):each[j] for j,t in enumerate(s.CUTS)}),per_mask
        def score(tops):
            order=tops[:,eligible]
            gain=np.where(order==s.ENC_PAD,0,y[m.starts[eligible,None]+np.where(order==s.ENC_PAD,0,order)])
            scores=np.stack([values(x) for x in tops])
            np.testing.assert_allclose(gain@m.discount/m.ideal[eligible],scores,rtol=0,atol=6e-16)
            return *split(scores),gain
        baseline=np.load(control118,mmap_mode='r')
        refs={"v109":score(np.load(old/"veto.npy",mmap_mode="r")),"v118":score(baseline),
              "blend99":score(np.broadcast_to(np.load(old/"plain.npy",mmap_mode="r")[0],baseline.shape))}
        groups=dict(all=np.ones(len(contact),bool),contact=contact,no_contact=~contact)
        rows=[];actions=[];replicates=[];checks={}
        for v in (109,118):
            folder=s.PROJECT/f"results_v{v}/gap"
            if not (folder/"paired.csv").exists():folder=s.PROJECT/f"v{v}/reference/gap"
            recorded=pd.read_csv(folder/"paired.csv",dtype={"scenario":str},float_precision="round_trip").query("reference=='blend99'")
            assert len(recorded)==len(groups)*(len(s.CUTS)+2)
            for record in recorded.itertuples():
                mask=groups[record.stratum]
                np.testing.assert_allclose(refs[f"v{v}"][0][record.scenario][mask].mean(),record.ndcg,atol=1e-14,rtol=0)
                np.testing.assert_allclose(refs["blend99"][0][record.scenario][mask].mean(),record.reference_ndcg,atol=1e-14,rtol=0)
            rep=pd.read_csv(folder/"replicates.csv",float_precision="round_trip")
            np.testing.assert_allclose(refs[f"v{v}"][1],rep["veto" if v==109 else "intermittent"],atol=1e-14,rtol=0)
        for model in NAMES:
            tops=np.array(baseline,copy=True)
            with np.load(scratch/f"{model}.npz") as sparse:
                tops.reshape(-1,10)[sparse["slots"]]=sparse["ranks"]
            assert int(np.any(tops[0]!=np.load(old/"veto.npy",mmap_mode="r")[0],axis=1).sum())==receipt["full_top10_changes"][model]
            forecast,rep,right=score(tops)
            checks[model]={}
            for j,xx in enumerate(rep):
                replicates.append(dict(model=model,replicate=j,ndcg=xx,v109=refs["v109"][1][j],v118=refs["v118"][1][j],
                    delta=xx-refs["v109"][1][j],vs_v118=xx-refs["v118"][1][j],vs_blend99=xx-refs["blend99"][1][j]))
            for label,(reference,_,left) in refs.items():
                direct={}
                for target,key in [(1,"open"),(3,"contact")]:
                    present=right==target;before=left==target
                    diff=present.astype(float)-before
                    direct[key+"_delta"]=split((diff@m.discount)*target/m.ideal[eligible])[0]
                    direct[key+"_in"]=split((present&~before).sum(axis=2))[0]
                    direct[key+"_out"]=split((~present&before).sum(axis=2))[0]
                move=(left==3)!=(right==3)
                counts=(right[0]==1).sum(axis=1)-(left[0]==1).sum(axis=1)
                checks[model][label]=dict(contact_rank_changed_any=int(move.any(axis=(0,2)).sum()),
                    full_queries_gaining_open=int((counts>0).sum()),full_queries_losing_open=int((counts<0).sum()),
                    full_net_open_slots=int(counts.sum()),full_net_contact_slots=int((right[0]==3).sum()-(left[0]==3).sum()))
                for scenario,x in forecast.items():
                    diff=x-reference[scenario]
                    np.testing.assert_allclose(diff,direct["contact_delta"][scenario]+direct["open_delta"][scenario],atol=2e-15,rtol=0)
                    for tag,where in groups.items():
                        d=diff[where];w=np.ones(len(d));labels=cluster[where]
                        c=ci(d,w,labels)
                        key=dict(scenario=scenario,stratum=tag,model=model,reference=label,n=len(d))
                        rows.append(dict(**key,clusters=c["clusters"],ndcg=x[where].mean(),reference_ndcg=reference[scenario][where].mean(),
                            delta=c["mean"],low95=c["ci95"][0],high95=c["ci95"][1],wins=int((d>1e-14).sum()),losses=int((d< -1e-14).sum())))
                        effect=dict(key)
                        for k,z in direct.items():
                            if k.endswith("_delta"):
                                e=ci(z[scenario][where],w,labels)
                                effect.update({k:e["mean"],k+"_low95":e["ci95"][0],k+"_high95":e["ci95"][1]})
                            else:effect[k]=z[scenario][where].sum()
                        actions.append(effect)
        receipt.update(eligible=len(cluster),eligible_with_contact=int(contact.sum()),clusters=int(len(np.unique(cluster))),
            verified_aggregate_controls=True,by_model=checks,
            design="D4 grammar recomputed from unlabelled query and title. V109 and V118 top-ten controls replayed for every mask and horizon. V142 adds each grammar correction to V118 after censoring the matching item view counts.",
            direct_effects="Same full query IDCG for each contribution. Entries and exits count changes in positional action indicators, including moves inside the first ten.",
            intervals="Pointwise 95% paired intervals clustered by full-history repeat component, masks and cutoffs averaged within query. Historical dates reused.")
        OUT.mkdir(parents=True,exist_ok=True)
        assert len(rows)==len(actions)==len(NAMES)*len(groups)*len(refs)*(len(s.CUTS)+2)
        summary=pd.DataFrame(rows)
        summary.to_csv(OUT/"paired.csv",index=False)
        pd.DataFrame(actions).to_csv(OUT/"actions.csv",index=False)
        pd.DataFrame(replicates).to_csv(OUT/"replicates.csv",index=False)
        s.write_json(OUT/"audit.json",receipt)
        print(summary.query("scenario in ['full','test_mix'] and stratum=='all'").to_string(index=False))
    s.measure(dst,old,work,OUT,observer=compare)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("language","freeze","measure"))
    cli.add_argument("--isolated",type=Path,default=Path("/tmp/scoring98"))
    cli.add_argument("--work",type=Path,default=Path("/tmp/gap98"))
    args=cli.parse_args();dst=args.isolated.resolve();work=args.work.resolve()
    assert dst!=s.PROJECT and (dst/".isolated98").read_text()==str(work)
    scratch=dst/"shift142";scratch.mkdir(exist_ok=True)
    if args.stage=="language":return language(dst,scratch,work)
    sys.path.insert(0,str(dst))
    import v107,v108,v109,v118,v134,v140,v142
    for pkg in (v107,v108,v109,v118,v134,v140,v142):
        pkg.__path__=[str(s.PROJECT/pkg.__name__)]
    (freeze if args.stage=="freeze" else measure)(dst,scratch,work)

if __name__=="__main__":main()
