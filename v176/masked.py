"""V176 whole-slate contact votes on the original D0→D4 incomplete-history replay."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
from v171 import gap as original
from v171.gap import s,np,pd,previous,replay_directory,text_delta,columns,restore142,restore146,restore150,restore161

NAMES=("majority","strict","rescue")
OUT=s.PROJECT/"results_v176/gap"
BASE=original.OUT/".scratch"

def load_rule():
    # The training-time imports resolve V27 et al. against the parent checkout.
    # Keep only the pure scoring function before resolving the isolated graph.
    initial=set(sys.modules)
    with patch.object(sys,"path",list(sys.path)):
        from v176.guard import guard,NAMES as names
    for key in set(sys.modules)-initial:
        if key.partition(".")[0].lstrip("v").isdigit() and key.startswith("v"):
            sys.modules.pop(key,None)
    assert tuple(names)==NAMES
    return guard

def replay_specific(ref):
    trial=json.loads((BASE/"trial.json").read_text())
    assert trial["files"]["specific"]==s.sha(BASE/"specific.npz")
    arr=ref.copy()
    with np.load(BASE/"specific.npz") as saved:
        arr.reshape(-1,10)[saved["slots"]]=saved["ranks"]
    return arr

def freeze(dst,scratch,work,guard):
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
    accepted={k:np.zeros(ref.shape[:2],bool) for k in NAMES}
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
            updated=guard(state["view"],v161,proposed,probability)
            assert tuple(updated)==NAMES
            result={}
            for name,score in updated.items():
                picked=np.logical_or.reduceat(score!=v161,b.starts)
                accepted[name][i]=picked
                result[name]=np.where(np.repeat(picked,b.sizes),delta,0.)
                np.testing.assert_array_equal(score,v161+result[name])
            assert not (accepted["strict"][i]&~accepted["majority"][i]).any()
            assert not (accepted["majority"][i]&~accepted["rescue"][i]).any()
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
                np.testing.assert_array_equal(tops[name][i,active],specific[i,active])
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
    np.savez_compressed(scratch/"accepted.npz",**accepted)
    s.write_json(scratch/"trial.json",dict(primary="majority",base_full_sha256=s.sha(BASE/"base_full.npy"),fitted=check,text=lang,intent=text,history=history,
        verified_specific_rankings=len(calls),verified_full_v161_scores=True,specific_sha256=receipt["files"]["specific"],
        selected_sha256=s.sha(scratch/"accepted.npz"),heads=heads,guard_sha256=s.sha(s.PROJECT/"v176/guard.py"),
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
    print("V176 contact vote rankings frozen",flush=True)

def rank_movements(m,y,eligible,contact,ref,tops,scratch,values,model):
    """Verify the metric by item movements, including displaced rows with zero change."""
    events=[];stats=[];anonymous={};items={}
    discounts=np.r_[0.,m.discount]
    with np.load(BASE/"adjustments.npz") as saved:
        offsets={t:saved[f"specific_{t}"] for t in s.CUTS}
    with np.load(scratch/"accepted.npz") as votes:
        accepted=votes[model]
    all_contact=np.zeros(len(eligible),bool)
    all_contact[eligible]=contact
    for i,(left,right) in enumerate(zip(ref,tops)):
        rep,j=divmod(i-1,len(s.CUTS)) if i else (-1,0)
        cut=s.CUTS[j]
        changed=(offsets[cut]!=0)&np.repeat(accepted[i],m.sizes)
        active=np.logical_or.reduceat(changed,m.starts)
        differs=(right!=left).any(axis=1)
        np.testing.assert_array_equal(active,accepted[i])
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
                delta=hit*weight/m.ideal[q]
                gains[q,int(hit==3)]+=delta
                events.append(dict(model=model,replicate=rep,cutoff=cut,slate=anon,item=key,correction=offsets[cut][index],
                    rank_before=src,rank_after=dst,target=hit,delta=delta))
        diff=values(right)-values(left)
        np.testing.assert_allclose(gains[eligible].sum(axis=1),diff,rtol=0,atol=1e-15)
        direct=gains[eligible].mean(axis=0)
        stats.append(dict(model=model,replicate=rep,cutoff=cut,adjusted_rows=int(changed.sum()),
            eligible_adjusted_rows=int(np.add.reduceat(changed,m.starts,dtype=np.int64)[eligible].sum()),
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
    assert receipt["history"]["adjustments"]==s.sha(BASE/"adjustments.npz")
    assert receipt["selected_sha256"]==s.sha(scratch/"accepted.npz")
    assert receipt["specific_sha256"]==s.sha(BASE/"specific.npz") and receipt["verified_specific_rankings"]==61
    assert receipt["heads"]==json.loads((OUT/"full_audit.json").read_text())["heads"]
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
        ref171=replay_specific(ref161)
        refs={"specific":score(ref171),"v161":score(ref161),"v150":score(ref150),"v146":score(ref146),
              "v109":score(np.load(old/"veto.npy",mmap_mode="r")),
              "blend99":score(np.broadcast_to(np.load(old/"plain.npy",mmap_mode="r")[0],baseline.shape))}
        groups=dict(all=np.ones(len(contact),bool),contact=contact,no_contact=~contact)
        rows=[];actions=[];replicates=[];checks={}
        for v in (109,146,150,161,171):
            model_ref="specific" if v==171 else f"v{v}"
            folder=s.PROJECT/f"results_v{v}/gap"
            if not (folder/"paired.csv").exists():folder=s.PROJECT/f"v{v}/reference/gap"
            recorded=pd.read_csv(folder/"paired.csv",dtype={"scenario":str},float_precision="round_trip").query("reference=='blend99'")
            if v!=109:recorded=recorded[recorded.model=={146:"separate",150:"both",161:"repeated",171:"specific"}[v]]
            assert len(recorded)==len(groups)*(len(s.CUTS)+2)
            for record in recorded.itertuples():
                mask=groups[record.stratum]
                np.testing.assert_allclose(refs[model_ref][0][record.scenario][mask].mean(),record.ndcg,atol=1e-14,rtol=0)
                np.testing.assert_allclose(refs["blend99"][0][record.scenario][mask].mean(),record.reference_ndcg,atol=1e-14,rtol=0)
            rep=pd.read_csv(folder/"replicates.csv",float_precision="round_trip")
            if v!=109:rep=rep[rep.model=={146:"separate",150:"both",161:"repeated",171:"specific"}[v]]
            np.testing.assert_allclose(refs[model_ref][1],rep["veto" if v==109 else "ndcg"],atol=1e-14,rtol=0)
        with np.load(BASE/"adjustments.npz") as file,np.load(scratch/"accepted.npz") as votes:
            masks={k:(file["specific_0"]!=0)&np.repeat(votes[k][0],m.sizes) for k in NAMES}
        coverage={}
        for name,mask in masks.items():
            active=np.logical_or.reduceat(mask,m.starts)[eligible]
            coverage[name]=dict(queries=int(active.sum()),contact_queries=int((active&contact).sum()),
                rows=int(np.add.reduceat(mask,m.starts,dtype=np.int64)[eligible].sum()))
        receipt["eligible_coverage"]=coverage
        all_effects=[];all_moves=[]
        for model in NAMES:
            tops=np.array(ref161,copy=True)
            with np.load(scratch/f"{model}.npz") as sparse:
                tops.reshape(-1,10)[sparse["slots"]]=sparse["ranks"]
            assert int(np.any(tops[0]!=np.load(old/"veto.npy",mmap_mode="r")[0],axis=1).sum())==receipt["full_top10_changes"][model]
            changed=np.any(tops[0,eligible]!=ref161[0,eligible],axis=1)
            coverage[model].update(changed_top10=int(changed.sum()),changed_contact_top10=int((changed&contact).sum()))
            forecast,rep,right=score(tops)
            effects,moves=rank_movements(m,y,eligible,contact,ref161,tops,scratch,values,model)
            all_effects.append(effects);all_moves.append(moves)

            checks[model]={}
            for j,xx in enumerate(rep):
                part=effects[effects.replicate==j]
                assert list(part.cutoff)==list(s.CUTS)
                np.testing.assert_allclose(part.delta@s.SHARES,xx-refs["v161"][1][j],atol=1e-15,rtol=0)
                replicates.append(dict(model=model,replicate=j,ndcg=xx,specific=refs["specific"][1][j],vs_specific=xx-refs["specific"][1][j],v109=refs["v109"][1][j],v146=refs["v146"][1][j],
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
                        for target,action in [(1,"open"),(3,"contact")]:
                            count=(right==target).sum(axis=2)-(left==target).sum(axis=2)
                            effect[action+"_slots"]=float(split(count)[0][scenario][where].sum())
                        for k,z in direct.items():
                            if k.endswith("_delta"):
                                e=ci(z[scenario][where],w,labels)
                                effect.update({k:e["mean"],k+"_low95":e["ci95"][0],k+"_high95":e["ci95"][1]})
                            else:effect[k]=z[scenario][where].sum()
                        actions.append(effect)
        receipt.update(eligible=len(cluster),eligible_with_contact=int(contact.sum()),clusters=int(len(np.unique(cluster))),
            verified_aggregate_controls=True,by_model=checks,
            design="V176 whole-slate votes on V171 specific relative to V161. Use the exact D0 V6 probability arrays from the earlier full check. Recompute V161 and the guard on every mask and cutoff, with the corresponding masked V171 offsets. Historical dates reused.",
            movements="Only eligible slates where at least one top-ten position changed. Query and item numbers are local sequential labels without source identifiers. Rank 0 means outside top ten. Replicate -1 denotes complete history. Only reported item gains are summed within a slate. Per-mask NDCG divides by all eligible slates.",
            direct_effects="Same full query IDCG for each contribution. Entries and exits count changes in positional action indicators, including moves inside the first ten.",
            intervals="Pointwise 95% paired intervals clustered by full-history repeat component, masks and cutoffs averaged within query. Historical dates reused.")
        OUT.mkdir(parents=True,exist_ok=True)
        assert len(rows)==len(actions)==len(NAMES)*len(groups)*len(refs)*(len(s.CUTS)+2)
        summary=pd.DataFrame(rows)
        for historical,current in [("full.csv",summary),("full_actions.csv",pd.DataFrame(actions))]:
            previous=pd.read_csv(OUT/historical,float_precision="round_trip")
            keys=["scenario","stratum","reference","model"]
            aligned=current.set_index(keys).loc[previous.set_index(keys).index]
            assert len(aligned)==len(previous)==27
            for col in previous.columns.difference(keys):
                np.testing.assert_allclose(aligned[col].to_numpy(),previous[col].to_numpy(),atol=2e-15,rtol=0,err_msg=historical+" "+col)
            receipt["verified_"+historical]=dict(rows=len(previous),sha256=s.sha(OUT/historical))
        pd.concat(all_effects).to_csv(OUT/"mask_effects.csv",index=False)
        pd.concat(all_moves).to_csv(OUT/"moves.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
        summary.to_csv(OUT/"paired.csv",index=False)
        pd.DataFrame(actions).to_csv(OUT/"actions.csv",index=False)
        pd.DataFrame(replicates).to_csv(OUT/"replicates.csv",index=False)
        s.write_json(OUT/"audit.json",receipt)
        print(summary.query("scenario in ['full','test_mix'] and stratum=='all'").to_string(index=False))
    s.measure(dst,old,work,OUT,observer=compare)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","measure"))
    cli.add_argument("--isolated",type=Path,default=Path("/tmp/scoring98"))
    cli.add_argument("--work",type=Path,default=Path("/tmp/gap98"))
    args=cli.parse_args();dst=args.isolated.resolve();work=args.work.resolve()
    assert dst!=s.PROJECT and (dst/".isolated98").read_text()==str(work)
    scratch=OUT/".scratch";scratch.mkdir(exist_ok=True,parents=True)
    if args.stage=="freeze":guard=load_rule()
    sys.path.insert(0,str(dst))
    import v107,v108,v109,v118
    for pkg in (v107,v108,v109,v118):
        pkg.__path__=[str(s.PROJECT/pkg.__name__)]
    if args.stage=="freeze":return freeze(dst,scratch,work,guard)
    measure(dst,scratch,work)

if __name__=="__main__":main()
