"""D0-trained V178 veto on D4, then same-slate V183 duplicate penalties."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
from v178 import masked as predecessor
from v178.masked import s,np,pd,restore161,restore150,restore146

NAMES=("expensive","copies")
OUT=s.PROJECT/"results_v183/gap"
BASE=predecessor.OUT/".scratch"

def load_rules():
    initial=set(sys.modules)
    with patch.object(sys,"path",list(sys.path)):
        from v178.edge import edge
        from v180.context import ordered
        from v183.duplicate import shifts
    for key in set(sys.modules)-initial:
        if key.partition(".")[0].lstrip("v").isdigit() and key.startswith("v"):
            sys.modules.pop(key,None)
    return edge,ordered,shifts

def references(dst):
    old=np.load(dst/"shift118/intermittent.npy",mmap_mode="r")
    v161=restore161(dst,restore150(dst,restore146(dst,old)))
    v178=v161.copy()
    source=json.loads((BASE/"trial.json").read_text())
    assert source["files"]["veto"]==s.sha(BASE/"veto.npz")
    with np.load(BASE/"veto.npz") as data:
        v178.reshape(-1,10)[data["slots"]]=data["ranks"]
    return v161,v178

def freeze(dst,scratch,work,rules):
    from evaluate import PreparedNDCG
    edge,ordered,shifts=rules
    recorded=json.loads((BASE/"trial.json").read_text())
    assert recorded["fit_dates"]==[0] and recorded["score_dates"]==[4]
    assert recorded["edge_sha256"]==s.sha(s.PROJECT/"v178/edge.py")
    group=np.load(dst/"cache/g_test.npy")
    item=np.load(dst/"cache/item_test.npy")
    encoder=PreparedNDCG(group,item,np.zeros_like(item))
    rows=np.load(work/"provenance/test_rows.npy")
    np.testing.assert_array_equal(rows,np.flatnonzero(np.load(s.PROJECT/"cache/day_train.npy")==4))
    def file(path,part):return path/f"results_v41/title/signatures_{part}.npy"
    sig=np.load(file(s.PROJECT,"train"),mmap_mode="r")[rows,0]
    np.testing.assert_array_equal(sig,np.load(file(dst,"test"),mmap_mode="r")[:,0])
    a=np.load(dst/"cache/X_test.npy",mmap_mode="r")
    b=SimpleNamespace(d=SimpleNamespace(name="test",group=group,item=item,rows=np.arange(len(item))),
                      starts=encoder.starts,sizes=encoder.sizes)
    corrections={};coverage={}
    for t in s.CUTS:
        x=a.copy()
        x[(x[:,8]>0)&(x[:,10]<t),8]=0
        d=shifts(b,x,sig)
        for k in NAMES:
            assert np.all(np.isin(d[k],[0.,-.1,-.4])) and not d[k][x[:,8]>0].any()
            corrections[f"{k}_{t}"]=d[k]
        coverage[t]={k:int((d[k]!=0).sum()) for k in NAMES}
    np.savez_compressed(scratch/"offsets.npz",**corrections)
    v161,v178=references(dst)
    tops={k:np.empty_like(v178) for k in NAMES}
    state=dict(i=0)
    def predict(view,x,original,proposal,probability):
        i=state["i"];state["i"]+=1
        t=s.CUTS[(i-1)%len(s.CUTS)] if i else 0
        np.testing.assert_array_equal(view.d.group,group)
        np.testing.assert_array_equal(view.d.item,item)
        np.testing.assert_array_equal(x[:,8],np.where((a[:,8]>0)&(a[:,10]<t),0,a[:,8]))
        np.testing.assert_array_equal(s.top_tens(encoder,original),v161[i])
        updated=edge(b,x,original,proposal,probability)
        base=ordered(b,proposal,updated["veto"])
        np.testing.assert_array_equal(s.top_tens(encoder,base),v178[i])
        if i==0:
            np.save(scratch/"base_full.npy",base)
            print("V178 ordered full score archived",flush=True)
        for k in NAMES:
            delta=corrections[f"{k}_{t}"]
            active=np.logical_or.reduceat(delta!=0,b.starts)
            tops[k][i]=s.top_tens(encoder,base+delta)
            np.testing.assert_array_equal(tops[k][i,~active],v178[i,~active])
        return updated
    replay=scratch/"v178"
    predecessor.freeze(dst,replay,work,predict)
    assert state["i"]==len(v161)==61
    trial=json.loads((replay/"trial.json").read_text())
    for k,v in recorded.items():
        if k!="peak_freeze_rss_mib":assert trial[k]==v,k
    files={}
    for k,ranks in tops.items():
        slot=np.flatnonzero(np.any(ranks!=v178,axis=2))
        f=scratch/f"{k}.npz"
        np.savez_compressed(f,slots=slot,ranks=ranks.reshape(-1,10)[slot])
        files[k]=s.sha(f)
    s.write_json(scratch/"trial.json",dict(primary="expensive",design="D0 fit, D4 predictions, original D0→4 masks. Exact V41 long-title codes agree for isolated D4 and D4 rows in the original train cache. Recompute V178 on each mask, restore continuous scores while preserving all ranks. V183 penalties depend on within-slate attributes and the censored view field alone, recomputed for each horizon. Historical comparisons.",
        files=files,fit_dates=[0],score_dates=[4],verified_v161_rankings=61,verified_v178_rankings=61,
        v178_trial_sha256=s.sha(BASE/"trial.json"),v178_veto_sha256=trial["files"]["veto"],v161_base_sha256=trial["base_full_sha256"],
        base_full_sha256=s.sha(scratch/"base_full.npy"),offsets_sha256=s.sha(scratch/"offsets.npz"),
        horizon_rows=coverage,cutoffs=list(s.CUTS),weights=s.SHARES.tolist(),masks=s.MASKS,
        signature_sha256=s.sha(file(dst,"test")),source_sha256={p:s.sha(s.PROJECT/p) for p in ("v178/masked.py","v178/edge.py","v180/context.py","v183/duplicate.py","v41/template.py")}))
    print("V183 rankings frozen",flush=True)

def rank_movements(m,y,eligible,contact,ref,tops,scratch,values,model):
    """Verify the metric by item movements, including displaced rows with zero change."""
    events=[];stats=[];anonymous={};items={}
    discounts=np.r_[0.,m.discount]
    with np.load(scratch/"offsets.npz") as saved:
        offsets={t:saved[f"{model}_{t}"] for t in s.CUTS}
    all_contact=np.zeros(len(eligible),bool)
    all_contact[eligible]=contact
    for i,(left,right) in enumerate(zip(ref,tops)):
        rep,j=divmod(i-1,len(s.CUTS)) if i else (-1,0)
        cut=s.CUTS[j]
        changed=offsets[cut]!=0
        active=np.logical_or.reduceat(changed,m.starts)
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
    assert tuple(receipt["files"])==NAMES
    for k,h in receipt["files"].items():assert s.sha(scratch/f"{k}.npz")==h
    assert receipt["verified_v161_rankings"]==receipt["verified_v178_rankings"]==61
    assert receipt["base_full_sha256"]==s.sha(scratch/"base_full.npy")
    assert receipt["offsets_sha256"]==s.sha(scratch/"offsets.npz")
    assert receipt["v178_trial_sha256"]==s.sha(BASE/"trial.json")
    assert receipt["v178_veto_sha256"]==s.sha(BASE/"veto.npz")
    old=dst/"shift109"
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
        ref161,ref178=references(dst)
        np.testing.assert_array_equal(s.top_tens(m,np.load(scratch/"base_full.npy")),ref178[0])
        refs={"v178":score(ref178),"v161":score(ref161),"specific":score(predecessor.replay_specific(ref161)),
              "blend99":score(np.broadcast_to(np.load(old/"plain.npy",mmap_mode="r")[0],ref161.shape))}
        groups=dict(all=np.ones(len(contact),bool),contact=contact,no_contact=~contact)
        rows=[];actions=[];replicates=[];checks={}
        for v,model_ref,hypothesis in ((161,"v161","repeated"),(171,"specific","specific"),(178,"v178","veto")):
            folder=s.PROJECT/f"results_v{v}/gap"
            if not (folder/"paired.csv").exists():folder=s.PROJECT/f"v{v}/reference/gap"
            recorded=pd.read_csv(folder/"paired.csv",dtype={"scenario":str},float_precision="round_trip").query("reference=='blend99'")
            recorded=recorded[recorded.model==hypothesis]
            assert len(recorded)==len(groups)*(len(s.CUTS)+2)
            for record in recorded.itertuples():
                mask=groups[record.stratum]
                np.testing.assert_allclose(refs[model_ref][0][record.scenario][mask].mean(),record.ndcg,atol=1e-14,rtol=0)
                np.testing.assert_allclose(refs["blend99"][0][record.scenario][mask].mean(),record.reference_ndcg,atol=1e-14,rtol=0)
            rep=pd.read_csv(folder/"replicates.csv",float_precision="round_trip")
            np.testing.assert_allclose(refs[model_ref][1],rep[rep.model==hypothesis].ndcg,atol=1e-14,rtol=0)
        with np.load(scratch/"offsets.npz") as file:
            masks={k:file[f"{k}_0"]!=0 for k in NAMES}
        coverage={}
        for name,mask in masks.items():
            active=np.logical_or.reduceat(mask,m.starts)[eligible]
            coverage[name]=dict(queries=int(active.sum()),contact_queries=int((active&contact).sum()),
                rows=int(np.add.reduceat(mask,m.starts,dtype=np.int64)[eligible].sum()))
        receipt["eligible_coverage"]=coverage
        all_effects=[];all_moves=[]
        for model in NAMES:
            tops=np.array(ref178,copy=True)
            with np.load(scratch/f"{model}.npz") as sparse:
                tops.reshape(-1,10)[sparse["slots"]]=sparse["ranks"]
            delta=np.load(scratch/"offsets.npz")[f"{model}_0"]
            full=np.load(scratch/"base_full.npy")+delta
            np.testing.assert_array_equal(tops[0],s.top_tens(m,full))
            np.testing.assert_allclose(m.per_query(full)[eligible],values(tops[0]),rtol=0,atol=1.e-15)
            changed=np.any(tops[0,eligible]!=ref178[0,eligible],axis=1)
            coverage[model].update(changed_top10=int(changed.sum()),changed_contact_top10=int((changed&contact).sum()))
            forecast,rep,right=score(tops)
            effects,moves=rank_movements(m,y,eligible,contact,ref178,tops,scratch,values,model)
            all_effects.append(effects);all_moves.append(moves)

            checks[model]={}
            for j,xx in enumerate(rep):
                part=effects[effects.replicate==j]
                assert list(part.cutoff)==list(s.CUTS)
                np.testing.assert_allclose(part.delta@s.SHARES,xx-refs["v178"][1][j],atol=1e-15,rtol=0)
                replicates.append(dict(model=model,replicate=j,ndcg=xx,delta=xx-refs["v178"][1][j],
                    opens=part.opens@s.SHARES,contacts=part.contacts@s.SHARES,
                    **{k:r[1][j] for k,r in refs.items()},**{"vs_"+k:xx-r[1][j] for k,r in refs.items()}))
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
            movements="Only eligible slates where at least one top-ten position changed. Query and item numbers are local sequential labels without source identifiers. Rank 0 means outside top ten. Replicate -1 denotes complete history. Only reported item gains are summed within a slate. Per-mask NDCG divides by all eligible slates.",
            direct_effects="Same full query IDCG for each contribution. Entries and exits count changes in positional action indicators, including moves inside the first ten.",
            intervals="Pointwise 95% paired intervals clustered by full-history repeat component, masks and cutoffs averaged within query. Historical dates reused.")
        OUT.mkdir(parents=True,exist_ok=True)
        assert len(rows)==len(actions)==len(NAMES)*len(groups)*len(refs)*(len(s.CUTS)+2)
        summary=pd.DataFrame(rows)
        summary.query("scenario=='full'").to_csv(OUT/"full.csv",index=False)
        pd.DataFrame(actions).query("scenario=='full'").to_csv(OUT/"full_actions.csv",index=False)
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
    if args.stage=="freeze":rules=load_rules()
    sys.path.insert(0,str(dst))
    import v107,v108,v109,v118
    for pkg in (v107,v108,v109,v118):
        pkg.__path__=[str(s.PROJECT/pkg.__name__)]
    if args.stage=="freeze":return freeze(dst,scratch,work,rules)
    measure(dst,scratch,work)

if __name__=="__main__":main()
