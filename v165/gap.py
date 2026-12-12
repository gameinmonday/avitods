"""D0→D4 replay of V165 once on V161 repeated with per-item movement checks."""
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch
from v161.gap import s,np,pd,previous,replay_directory,text_delta,columns,restore142,restore146,restore150

NAMES=("once",)
OUT=s.PROJECT/"results_v165/gap"

def validate(dst,scratch,work):
    from v165.focus import changes,check
    from v161.vintage import changes as vintage
    check()
    fields=["day","item_age_days","user_views_7d","user_item_views_7d","user_logcat_views_7d",
            "user_item_hours_since_view","user_logcat_hours_since_view"]
    raw=dst/"data/test.csv.gz"
    assert "target" not in pd.read_csv(raw,nrows=0).columns
    frame=pd.read_csv(raw,usecols=fields)
    assert frame.day.eq(4).all() and len(frame)==646811
    a=np.load(dst/"cache/X_test.npy",mmap_mode="r")
    for i,column in zip([2,7,8,9,10,12],fields[1:]):
        np.testing.assert_array_equal(a[:,i],frame[column].to_numpy(dtype=a.dtype))
    total,own,category,hours,latest=[frame[k].to_numpy(float) for k in fields[2:]]
    valid=(own==1)&(total>=category)&(category>1)&np.isfinite(latest)&np.isfinite(total)
    direct=(category-1)/np.maximum(1,total-1)
    eligible=valid&(direct>.8)
    arrays={"flags":eligible}
    counts={}
    previous_file=dst/"shift161/adjustments.npz"
    assert s.sha(previous_file)==json.loads((dst/"shift161/history.json").read_text())["adjustments"]
    with np.load(previous_file) as frozen:
        for cut in s.CUTS:
            x=a[:,:13].copy()
            hidden=(x[:,8]>0)&(x[:,10]<cut)
            x[hidden,8]=0
            # Re-evaluate both rules from censored item counts. The supplied
            # category and all-item aggregates predate the impression.
            base=vintage(x)["repeated"]
            delta=changes(x)["once"]
            np.testing.assert_array_equal(base,frozen[f"repeated_{cut}"]/100.)
            np.testing.assert_array_equal(delta,-.10*(eligible&~(hours<cut)))
            assert not (base*delta).any()
            arrays[f"repeated_{cut}"]=frozen[f"repeated_{cut}"]
            arrays[f"once_{cut}"]=np.rint(delta*100).astype(np.int8)
            counts[str(cut)]=int((delta!=0).sum())
    assert counts['0']==683
    file=scratch/"adjustments.npz"
    np.savez_compressed(file,**arrays)
    receipt=dict(fields=fields,prediction_days=[4],counts=counts,
        inputs={name:s.sha(dst/name) for name in ("data/test.csv.gz","cache/X_test.npy","cache/g_test.npy","shift161/adjustments.npz")},
        source={name:s.sha(s.PROJECT/name) for name in ("v161/vintage.py","v165/focus.py")},adjustments=s.sha(file))
    s.write_json(scratch/"history.json",receipt)
    print("Recomputed both prior-view rules under the five history cutoffs",counts,flush=True)

def restore161(dst,ref150):
    folder=dst/"shift161"
    trial=json.loads((folder/"trial.json").read_text())
    assert trial["files"]["repeated"]==s.sha(folder/"repeated.npz")
    assert trial["v150_sha256"]==s.sha(dst/"shift150/both.npz")
    result=np.array(ref150,copy=True)
    with np.load(folder/"repeated.npz") as file:
        result.reshape(-1,10)[file["slots"]]=file["ranks"]
    return result

def freeze(dst,scratch,work):
    from v27 import uncertainty as u
    from v20 import recent
    from v118.trajectory import keys
    from v118.skip import adjustment
    path150=dst/"shift150"
    check=json.loads((path150/"validated.json").read_text())
    history=json.loads((scratch/"history.json").read_text())
    assert history["prediction_days"]==[4]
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
            # Check both item-view rules on the actual X for every mask/cutoff,
            # without accessing the historical outcome table.
            total,own,category=x[:,7:10].astype(float).T
            concentration=(category-own)/np.maximum(1.,total-own)
            known=np.isfinite(x[:,12])&np.isfinite(total)&(category>own)&(total>=category)
            once=-.10*((own==1)&known&(concentration>.80))
            np.testing.assert_array_equal(once,terms[f"once_{cut}"]/100.)
            np.testing.assert_array_equal(terms[f"repeated_{cut}"]!=0,
                (own>1)&(x[:,10]>=0)&(24.*x[:,2].astype(float)-3.-x[:,10]>2160.))
            result={"once":once}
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
                assert np.isfinite(delta).all() and np.all(delta<=0) and not (delta[terms["flags"]==0]!=0).any()
                active=np.logical_or.reduceat(delta!=0,b.starts)
                tops[name][i]=rank(encoder,v161+delta)
                np.testing.assert_array_equal(tops[name][i,~active],ref161[i,~active])
                changes=int((state["fixed"][name]!=delta).sum())
                allowed=hidden&terms["flags"]
                np.testing.assert_array_equal(state["fixed"][name]!=delta,allowed)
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
    s.write_json(scratch/"trial.json",dict(primary="once",fitted=check,text=lang,intent=text,history=history,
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
    print("V165 once frozen",flush=True)

def rank_movements(m,y,eligible,contact,ref,tops,scratch,values):
    """Verify the metric by item movements, including displaced unpenalized rows."""
    events=[];stats=[];anonymous={};items={}
    discounts=np.r_[0.,m.discount]
    with np.load(scratch/"adjustments.npz") as saved:
        flags={t:saved[f"once_{t}"]!=0 for t in s.CUTS}
    all_contact=np.zeros(len(eligible),bool)
    all_contact[eligible]=contact
    for i,(left,right) in enumerate(zip(ref,tops)):
        rep,j=divmod(i-1,len(s.CUTS)) if i else (-1,0)
        cut=s.CUTS[j]
        penalty=flags[cut]
        active=np.logical_or.reduceat(penalty,m.starts)
        differs=(right!=left).any(axis=1)
        assert not (differs&~active).any()
        gains=np.zeros((len(eligible),2))
        edited=np.flatnonzero(eligible&differs)
        for q in edited:
            before={int(k):r for r,k in enumerate(left[q],1) if k!=s.ENC_PAD}
            after={int(k):r for r,k in enumerate(right[q],1) if k!=s.ENC_PAD}
            anon=anonymous.setdefault(int(q),len(anonymous)+1)
            for k in sorted(before.keys()|after.keys()):
                src=before.get(k,0);dst=after.get(k,0)
                if src==dst:continue
                index=int(m.starts[q])+k
                key=items.setdefault(index,len(items)+1)
                hit=int(y[index])
                weight=discounts[dst]-discounts[src]
                assert (weight<0)==bool(penalty[index])
                delta=hit*weight/m.ideal[q]
                gains[q,int(hit==3)]+=delta
                events.append(dict(replicate=rep,cutoff=cut,slate=anon,item=key,penalized=int(penalty[index]),
                    rank_before=src,rank_after=dst,target=hit,delta=delta))
        diff=values(right)-values(left)
        np.testing.assert_allclose(gains[eligible].sum(axis=1),diff,rtol=0,atol=1e-15)
        direct=gains[eligible].mean(axis=0)
        stats.append(dict(replicate=rep,cutoff=cut,penalized_rows=int(penalty.sum()),
            eligible_penalized_rows=int(np.add.reduceat(penalty,m.starts,dtype=np.int64)[eligible].sum()),
            active_queries=int((active&eligible).sum()),changed_top10=len(edited),
            changed_top10_contact=int(all_contact[edited].sum()),wins=int((diff>1.e-14).sum()),
            losses=int((diff< -1.e-14).sum()),delta=diff.mean(),opens=direct[0],contacts=direct[1]))
    return pd.DataFrame(stats),pd.DataFrame(events)

def measure(dst,scratch,work):
    from evaluate import PreparedNDCG
    from v27.uncertainty import ci
    receipt=json.loads((scratch/"trial.json").read_text())
    assert tuple(receipt["files"])==tuple(NAMES) and receipt["verified_v109_rankings"]==receipt["verified_v118_rankings"]==61
    for k,h in receipt["files"].items():assert s.sha(scratch/f"{k}.npz")==h
    assert receipt["v142_sha256"]==s.sha(dst/"shift142/purpose.npz")
    assert receipt["verified_v142_rankings"]==61 and receipt["fitted"]["dates"]==[0]
    assert receipt["verified_v146_rankings"]==61 and receipt["v146_sha256"]==s.sha(dst/"shift146/separate.npz")
    assert receipt["verified_v150_rankings"]==61 and receipt["v150_sha256"]==s.sha(dst/"shift150/both.npz")
    assert receipt["verified_v161_rankings"]==61 and receipt["v161_sha256"]==s.sha(dst/"shift161/repeated.npz")
    assert receipt["history"]["adjustments"]==s.sha(scratch/"adjustments.npz")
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
        ref150=restore150(dst,ref146)
        ref161=restore161(dst,ref150)
        refs={"v161":score(ref161),"v150":score(ref150),"v146":score(ref146),
              "v109":score(np.load(old/"veto.npy",mmap_mode="r")),
              "blend99":score(np.broadcast_to(np.load(old/"plain.npy",mmap_mode="r")[0],baseline.shape))}
        groups=dict(all=np.ones(len(contact),bool),contact=contact,no_contact=~contact)
        rows=[];actions=[];replicates=[];checks={}
        for v in (109,146,150,161):
            folder=s.PROJECT/f"results_v{v}/gap"
            if not (folder/"paired.csv").exists():folder=s.PROJECT/f"v{v}/reference/gap"
            recorded=pd.read_csv(folder/"paired.csv",dtype={"scenario":str},float_precision="round_trip").query("reference=='blend99'")
            if v!=109:recorded=recorded[recorded.model=={146:"separate",150:"both",161:"repeated"}[v]]
            assert len(recorded)==len(groups)*(len(s.CUTS)+2)
            for record in recorded.itertuples():
                mask=groups[record.stratum]
                np.testing.assert_allclose(refs[f"v{v}"][0][record.scenario][mask].mean(),record.ndcg,atol=1e-14,rtol=0)
                np.testing.assert_allclose(refs["blend99"][0][record.scenario][mask].mean(),record.reference_ndcg,atol=1e-14,rtol=0)
            rep=pd.read_csv(folder/"replicates.csv",float_precision="round_trip")
            if v!=109:rep=rep[rep.model=={146:"separate",150:"both",161:"repeated"}[v]]
            np.testing.assert_allclose(refs[f"v{v}"][1],rep["veto" if v==109 else "ndcg"],atol=1e-14,rtol=0)
        with np.load(scratch/"adjustments.npz") as file:
            masks={k:file[f"{k}_0"]!=0 for k in NAMES}
        coverage={}
        for name,mask in masks.items():
            active=np.logical_or.reduceat(mask,m.starts)[eligible]
            coverage[name]=dict(queries=int(active.sum()),contact_queries=int((active&contact).sum()),
                rows=int(np.add.reduceat(mask,m.starts,dtype=np.int64)[eligible].sum()))
        receipt["eligible_coverage"]=coverage
        for model in NAMES:
            tops=np.array(ref161,copy=True)
            with np.load(scratch/f"{model}.npz") as sparse:
                tops.reshape(-1,10)[sparse["slots"]]=sparse["ranks"]
            assert int(np.any(tops[0]!=np.load(old/"veto.npy",mmap_mode="r")[0],axis=1).sum())==receipt["full_top10_changes"][model]
            changed=np.any(tops[0,eligible]!=ref161[0,eligible],axis=1)
            coverage[model].update(changed_top10=int(changed.sum()),changed_contact_top10=int((changed&contact).sum()))
            forecast,rep,right=score(tops)
            effects,moves=rank_movements(m,y,eligible,contact,ref161,tops,scratch,values)
            checks[model]={}
            for j,xx in enumerate(rep):
                part=effects[effects.replicate==j]
                assert list(part.cutoff)==list(s.CUTS)
                np.testing.assert_allclose(part.delta@s.SHARES,xx-refs["v161"][1][j],atol=1e-15,rtol=0)
                replicates.append(dict(model=model,replicate=j,ndcg=xx,v109=refs["v109"][1][j],v146=refs["v146"][1][j],
                    v150=refs["v150"][1][j],v161=refs["v161"][1][j],vs_v150=xx-refs["v150"][1][j],opens=part.opens@s.SHARES,contacts=part.contacts@s.SHARES,delta=xx-refs["v161"][1][j],vs_v109=xx-refs["v109"][1][j],
                    vs_v146=xx-refs["v146"][1][j],vs_blend99=xx-refs["blend99"][1][j]))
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
            design="V165 once on V161 repeated. Only the prior item view count is censored, with total and category aggregates fixed. The rule was selected from three V165 variants after reviewing the historical dates. D0-only model checkpoints including V146 calibration. Rebuild the rule from the unlabelled D4 file. Recompute previous exposures under each mask and remove hidden prior item views at every cutoff. All 61 control rankings replayed exactly.",
            movements="Only eligible slates where at least one top-ten position changed. Query and item numbers are local sequential labels without source identifiers. Rank 0 means outside top ten. Replicate -1 denotes complete history. Only reported item gains are summed within a slate. Per-mask NDCG divides by all eligible slates.",
            direct_effects="Same full query IDCG for each contribution. Entries and exits count changes in positional action indicators, including moves inside the first ten.",
            intervals="Pointwise 95% paired intervals clustered by full-history repeat component, masks and cutoffs averaged within query. Historical dates reused.")
        OUT.mkdir(parents=True,exist_ok=True)
        assert len(rows)==len(actions)==len(NAMES)*len(groups)*len(refs)*(len(s.CUTS)+2)
        summary=pd.DataFrame(rows)
        effects.to_csv(OUT/"mask_effects.csv",index=False)
        moves.to_csv(OUT/"moves.csv",index=False)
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
    scratch=OUT/".scratch";scratch.mkdir(exist_ok=True,parents=True)
    if args.stage=="validate":return validate(dst,scratch,work)
    sys.path.insert(0,str(dst))
    import v107,v108,v109,v118
    for pkg in (v107,v108,v109,v118):
        pkg.__path__=[str(s.PROJECT/pkg.__name__)]
    (freeze if args.stage=="freeze" else measure)(dst,scratch,work)

if __name__=="__main__":main()
