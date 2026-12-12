"""D0→D4 embargo trial for V150 versus the V146 separate fit trained on D0."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from v146 import gap as calibration
from v146.gap import s,np,pd,previous,replay_directory,text_delta,columns,restore142

NAMES=("both","rental","strong")
OUT=s.PROJECT/"results_v150/gap"

def validate(dst,scratch,work):
    from v148 import rental
    from v149 import opaque
    from v150 import intent
    calibration.validate(dst,scratch,work)
    fitted=json.loads((scratch/"validated.json").read_text())
    assert fitted==json.loads((dst/"shift146/trial.json").read_text())["fitted"]
    raw=dst/"data/test.csv.gz"
    assert "target" not in pd.read_csv(raw,nrows=0).columns
    ix=np.load(work/"provenance/test_rows.npy")
    assert len(ix)==646811 and np.all(np.load(dst/"cache/day_test.npy")==4)
    x=np.empty(len(ix),np.uint8)
    offers=np.empty_like(x)
    asks=np.empty(len(ix),bool)
    start=0
    for frame in pd.read_csv(raw,usecols=["query","title"],keep_default_na=False,chunksize=100000):
        sl=slice(start,start+len(frame))
        q,t=frame["query"],frame["title"]
        x[sl]=np.fromiter(map(opaque.traits,q,t),np.uint8,count=len(q))
        offers[sl]=np.fromiter(map(rental.title,t),np.uint8,count=len(q))
        asks[sl]=np.fromiter(map(rental.request,q),bool,count=len(q))
        start+=len(frame)
    assert start==len(ix)
    info={}
    for name,val,path in [("opaque",x,intent.OPAQUE/"train.npy"),("offers",offers,intent.RENTAL/"offers.npy"),("asks",asks,intent.RENTAL/"asks.npy")]:
        if path.exists():np.testing.assert_array_equal(np.load(path,mmap_mode="r")[ix],val)
        info[name]=dict(verified_historical_cache=path.exists(),counts=np.bincount(val).tolist())
    roles=np.load(dst/"shift142/grammar/test.npy")
    assert ((x==0)|(roles==0)).all()
    g=np.load(dst/"cache/g_test.npy")
    starts=np.r_[0,1+np.flatnonzero(np.diff(g))]
    b=SimpleNamespace(starts=starts,sizes=np.diff(np.r_[starts,len(g)]))
    a=np.load(dst/"cache/X_test.npy",mmap_mode="r")
    direct=np.repeat(np.logical_or.reduceat(x==1,b.starts),b.sizes)
    saved={}
    for cut in s.CUTS:
        z=a[:,:11].copy()
        z[(z[:,8]>0)&(z[:,10]<cut),8]=0
        d=intent.offsets(b,z,x,offers,asks)
        d["strong"]=-.30*(direct&(x%4==3)&(z[:,8]==0))
        np.testing.assert_array_equal(d["both"],d["rental"]+d["strong"])
        if cut==0:
            assert np.count_nonzero(d["both"])==3072
            assert np.count_nonzero(d["rental"])==1593 and np.count_nonzero(d["strong"])==1479
        # Lossless storage in hundredths. Earlier slate masks affect only the ranking base.
        for name in NAMES:
            encoded=np.rint(d[name]*100).astype(np.int8)
            np.testing.assert_array_equal(encoded/100.,d[name])
            saved[f"{name}_{cut}"]=encoded
    file=scratch/"offsets.npz"
    np.savez_compressed(file,**saved)
    receipt=dict(rows=len(ix),input_sha256=s.sha(raw),fields=["query","title"],features=info,offsets_sha256=s.sha(file),
        x_sha256=s.sha(dst/"cache/X_test.npy"),g_sha256=s.sha(dst/"cache/g_test.npy"),
        sources={p:s.sha(s.PROJECT/p) for p in ("v134/grammar.py","v148/rental.py","v149/opaque.py","v150/intent.py")})
    s.write_json(scratch/"text.json",receipt)
    print("D4 text rebuilt from query and title",receipt,flush=True)


def restore146(dst,ref118):
    path=dst/"shift146"
    receipt=json.loads((path/"trial.json").read_text())
    assert receipt["files"]["separate"]==s.sha(path/"separate.npz")
    assert receipt["v118_sha256"]==s.sha(dst/"shift118/intermittent.npy")
    assert receipt["fitted"]["dates"]==[0] and receipt["fitted"]["coef"]==[-.30,0.]
    result=np.array(ref118,copy=True)
    with np.load(path/"separate.npz") as file:
        result.reshape(-1,10)[file["slots"]]=file["ranks"]
    return result

def freeze(dst,scratch,work):
    from v27 import uncertainty as u
    from v20 import recent
    from v118.trajectory import keys
    from v118.skip import adjustment
    check=json.loads((scratch/"validated.json").read_text())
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
    assert check==json.loads((dst/"shift146/trial.json").read_text())["fitted"]
    text=json.loads((scratch/"text.json").read_text())
    assert text["input_sha256"]==lang["input_sha256"]
    for name,digest in text["sources"].items():assert s.sha(s.PROJECT/name)==digest
    for name,key in [("cache/X_test.npy","x_sha256"),("cache/g_test.npy","g_sha256")]:
        assert s.sha(dst/name)==text[key]
    assert s.sha(scratch/"offsets.npz")==text["offsets_sha256"]
    with np.load(scratch/"offsets.npz") as data:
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
            result={k:offsets[f"{k}_{cut}"]/100. for k in NAMES}
            np.testing.assert_array_equal(result["both"],result["strong"]+result["rental"])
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
                assert np.isfinite(delta).all() and not (delta[x[:,8]>0]!=0).any()
                active=np.logical_or.reduceat(delta!=0,b.starts)
                tops[name][i]=rank(encoder,v146+delta)
                np.testing.assert_array_equal(tops[name][i,~active],ref146[i,~active])
                changes=int((state["fixed"][name]!=delta).sum())
                assert changes==int((delta!=0).sum()-(state["fixed"][name]!=0).sum())
                record[name]=dict(affected=int(active.sum()),changed_scores=int((delta!=0).sum()),
                     censoring_changes=changes,
                     changed_top10=int(np.any(tops[name][i]!=ref[i],axis=1).sum()),
                     changed_vs_v146=int(np.any(tops[name][i]!=ref146[i],axis=1).sum()))
            masks[-1]["horizons"][str(cut)]=record
        original_freeze(dst,trial_folder,work,observer=collect)
    # Store only rows that differ from the verified V146 control.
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
        slot=np.flatnonzero(np.any(arr!=ref146,axis=2))
        file=scratch/f"{name}.npz"
        np.savez_compressed(file,slots=slot,ranks=arr.reshape(-1,10)[slot])
        files[name]=s.sha(file)
    s.write_json(scratch/"trial.json",dict(primary="both",fitted=check,text=lang,intent=text,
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
    print("V150 both and components frozen",flush=True)

def measure(dst,scratch,work):
    from evaluate import PreparedNDCG
    from v27.uncertainty import ci
    receipt=json.loads((scratch/"trial.json").read_text())
    assert tuple(receipt["files"])==tuple(NAMES) and receipt["verified_v109_rankings"]==receipt["verified_v118_rankings"]==61
    for k,h in receipt["files"].items():assert s.sha(scratch/f"{k}.npz")==h
    assert receipt["v142_sha256"]==s.sha(dst/"shift142/purpose.npz")
    assert receipt["verified_v142_rankings"]==61 and receipt["fitted"]["dates"]==[0]
    assert receipt["verified_v146_rankings"]==61 and receipt["v146_sha256"]==s.sha(dst/"shift146/separate.npz")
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
        ref146=restore146(dst,baseline)
        refs={"v146":score(ref146),"v142":score(restore142(dst,baseline)),
              "v109":score(np.load(old/"veto.npy",mmap_mode="r")),
              "blend99":score(np.broadcast_to(np.load(old/"plain.npy",mmap_mode="r")[0],baseline.shape))}
        groups=dict(all=np.ones(len(contact),bool),contact=contact,no_contact=~contact)
        rows=[];actions=[];replicates=[];checks={}
        for v in (109,142,146):
            folder=s.PROJECT/f"results_v{v}/gap"
            if not (folder/"paired.csv").exists():folder=s.PROJECT/f"v{v}/reference/gap"
            recorded=pd.read_csv(folder/"paired.csv",dtype={"scenario":str},float_precision="round_trip").query("reference=='blend99'")
            if v!=109:recorded=recorded[recorded.model=={142:"purpose",146:"separate"}[v]]
            assert len(recorded)==len(groups)*(len(s.CUTS)+2)
            for record in recorded.itertuples():
                mask=groups[record.stratum]
                np.testing.assert_allclose(refs[f"v{v}"][0][record.scenario][mask].mean(),record.ndcg,atol=1e-14,rtol=0)
                np.testing.assert_allclose(refs["blend99"][0][record.scenario][mask].mean(),record.reference_ndcg,atol=1e-14,rtol=0)
            rep=pd.read_csv(folder/"replicates.csv",float_precision="round_trip")
            if v!=109:rep=rep[rep.model=={142:"purpose",146:"separate"}[v]]
            np.testing.assert_allclose(refs[f"v{v}"][1],rep["veto" if v==109 else "ndcg"],atol=1e-14,rtol=0)
        for model in NAMES:
            tops=np.array(ref146,copy=True)
            with np.load(scratch/f"{model}.npz") as sparse:
                tops.reshape(-1,10)[sparse["slots"]]=sparse["ranks"]
            assert int(np.any(tops[0]!=np.load(old/"veto.npy",mmap_mode="r")[0],axis=1).sum())==receipt["full_top10_changes"][model]
            forecast,rep,right=score(tops)
            checks[model]={}
            for j,xx in enumerate(rep):
                replicates.append(dict(model=model,replicate=j,ndcg=xx,v109=refs["v109"][1][j],v142=refs["v142"][1][j],
                    v146=refs["v146"][1][j],delta=xx-refs["v146"][1][j],vs_v109=xx-refs["v109"][1][j],
                    vs_v142=xx-refs["v142"][1][j],vs_blend99=xx-refs["blend99"][1][j]))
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
            design="Apply V150 rental and uninflected-name offsets to the D0-only V146 separate score. D4 raw text regenerated from query and title. Recompute offsets after censoring view fields at every cutoff and rebuild previous exposures under the same masks. All V109, V118, V142 and V146 control rankings replayed exactly.",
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
    cli.add_argument("stage",choices=("validate","freeze","measure"))
    cli.add_argument("--isolated",type=Path,default=Path("/tmp/scoring98"))
    cli.add_argument("--work",type=Path,default=Path("/tmp/gap98"))
    args=cli.parse_args();dst=args.isolated.resolve();work=args.work.resolve()
    assert dst!=s.PROJECT and (dst/".isolated98").read_text()==str(work)
    scratch=dst/"shift150";scratch.mkdir(exist_ok=True)
    if args.stage=="validate":return validate(dst,scratch,work)
    sys.path.insert(0,str(dst))
    import v107,v108,v109,v118
    for pkg in (v107,v108,v109,v118):
        pkg.__path__=[str(s.PROJECT/pkg.__name__)]
    (freeze if args.stage=="freeze" else measure)(dst,scratch,work)

if __name__=="__main__":main()
