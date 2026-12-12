"""Recompute the V194 following bonus on the D0→4 partial-history replay."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
from v183 import gap as before
from v183.gap import s,np,pd,predecessor
OUT=s.PROJECT/'results_v194/gap'
OLD=before.OUT/'.scratch'
NAME='following'

def load_rules():
    initial=set(sys.modules)
    with patch.object(sys,'path',list(sys.path)):
        from v178.edge import edge
        from v180.context import ordered
        from v194.compare_views import changes
    for key in set(sys.modules)-initial:
        if key.partition('.')[0].lstrip('v').isdigit() and key.startswith('v'):
            sys.modules.pop(key,None)
    return edge,ordered,changes

def controls(dst):
    data=json.loads((OLD/'trial.json').read_text())
    assert data['fit_dates']==[0] and data['score_dates']==[4] and data['verified_v178_rankings']==61
    assert data['files']['expensive']==s.sha(OLD/'expensive.npz')
    assert data['offsets_sha256']==s.sha(OLD/'offsets.npz')
    v161,v178=before.references(dst)
    ref=v178.copy()
    with np.load(OLD/'expensive.npz') as z:
        ref.reshape(-1,10)[z['slots']]=z['ranks']
    return v161,v178,ref

def freeze(dst,scratch,work,rules):
    from evaluate import PreparedNDCG
    edge,ordered,changes=rules
    group=np.load(dst/'cache/g_test.npy')
    item=np.load(dst/'cache/item_test.npy')
    encoder=PreparedNDCG(group,item,np.zeros_like(item))
    rows=np.load(work/'provenance/test_rows.npy')
    np.testing.assert_array_equal(rows,np.flatnonzero(np.load(s.PROJECT/'cache/day_train.npy')==4))
    a=np.load(dst/'cache/X_test.npy',mmap_mode='r')
    b=SimpleNamespace(d=SimpleNamespace(name='test',group=group,item=item,rows=np.arange(len(item))),
                      starts=encoder.starts,sizes=encoder.sizes)
    v161,v178,ref=controls(dst)
    corrections={};coverage={}
    for t in s.CUTS:
        x=a.copy()
        x[(x[:,8]>0)&(x[:,10]<t),8]=0
        v=changes(b,x)[NAME]
        assert np.all(np.isin(v,[0.,.18])) and not v[x[:,8]==0].any()
        corrections[t]=(v!=0)
        coverage[str(t)]=int(corrections[t].sum())
    del x,v
    np.savez_compressed(scratch/'active.npz',**{str(k):d for k,d in corrections.items()})
    tops=np.empty_like(ref)
    state=dict(i=0)
    def predict(view,x,original,proposal,probability):
        i=state['i'];state['i']+=1
        t=s.CUTS[(i-1)%len(s.CUTS)] if i else 0
        np.testing.assert_array_equal(view.d.group,group)
        np.testing.assert_array_equal(view.d.item,item)
        np.testing.assert_array_equal(x[:,8],np.where((a[:,8]>0)&(a[:,10]<t),0,a[:,8]))
        np.testing.assert_array_equal(s.top_tens(encoder,original),v161[i])
        updated=edge(b,x,original,proposal,probability)
        base=ordered(b,proposal,updated['veto'])
        np.testing.assert_array_equal(s.top_tens(encoder,base),v178[i])
        with np.load(OLD/'offsets.npz') as old:
            prior=base+old[f'expensive_{t}']
        np.testing.assert_array_equal(s.top_tens(encoder,prior),ref[i])
        delta=.18*corrections[t]
        active=np.logical_or.reduceat(delta!=0,b.starts)
        tops[i]=s.top_tens(encoder,prior+delta)
        np.testing.assert_array_equal(tops[i,~active],ref[i,~active])
        if i%15==0:print('V194 replay',i,flush=True)
        return updated
    replay=scratch/'v178'
    predecessor.freeze(dst,replay,work,predict)
    assert state['i']==len(v161)==61
    trial=json.loads((replay/'trial.json').read_text())
    recorded=json.loads((before.BASE/'trial.json').read_text())
    for k,v in recorded.items():
        if k!='peak_freeze_rss_mib':assert trial[k]==v,k
    slot=np.flatnonzero(np.any(tops!=ref,axis=2))
    np.savez_compressed(scratch/'following.npz',slots=slot,ranks=tops.reshape(-1,10)[slot])
    s.write_json(scratch/'trial.json',dict(primary=NAME,
        design='D0 model, D4 same-slate edits. Restore V183 full and censored rankings. Round pre-display item view hours to seconds after removing censored views. Apply +0.18 only with a strictly earlier view of another item up to ten minutes away.',
        fit_dates=[0],score_dates=[4],verified_v161_rankings=61,verified_v178_rankings=61,verified_v183_rankings=61,
        v183_trial_sha256=s.sha(OLD/'trial.json'),v183_expensive_sha256=s.sha(OLD/'expensive.npz'),
        ranks_sha256=s.sha(scratch/'following.npz'),active_sha256=s.sha(scratch/'active.npz'),
        horizon_rows=coverage,cutoffs=list(s.CUTS),weights=s.SHARES.tolist(),masks=s.MASKS,
        source_sha256={p:s.sha(s.PROJECT/p) for p in ('v178/masked.py','v183/gap.py','v194/masked.py','v194/compare_views.py','v194/interval.py')}))
    print('V194 rankings frozen',flush=True)

def measure(dst,scratch,work):
    from evaluate import PreparedNDCG
    from v27.uncertainty import ci
    receipt=json.loads((scratch/'trial.json').read_text())
    assert receipt['verified_v183_rankings']==61
    assert receipt['ranks_sha256']==s.sha(scratch/'following.npz')
    assert receipt['v183_trial_sha256']==s.sha(OLD/'trial.json')
    assert receipt['active_sha256']==s.sha(scratch/'active.npz')
    for p,h in receipt['source_sha256'].items():assert h==s.sha(s.PROJECT/p)
    def compare(values,original,by_cut,mix,contact,cluster):
        y=np.load(s.PROJECT/'cache/y_train.npy',mmap_mode='r')[np.load(work/'provenance/test_rows.npy')]
        m=PreparedNDCG(np.load(dst/'cache/g_test.npy'),np.load(dst/'cache/item_test.npy'),y)
        eligible=m.ideal>0
        np.testing.assert_array_equal(np.maximum.reduceat(y,m.starts)[eligible]==3,contact)
        _,_,ref=controls(dst)
        ranks=ref.copy()
        with np.load(scratch/'following.npz') as z:
            ranks.reshape(-1,10)[z['slots']]=z['ranks']
        def split(x):
            masks=x[1:].reshape(s.MASKS,len(s.CUTS),x.shape[1])
            each=masks.mean(axis=0)
            mixed=np.einsum('s,sq->q',s.SHARES,each)
            per_mask=np.einsum('s,rsq->rq',s.SHARES,masks).mean(axis=1)
            np.testing.assert_allclose(per_mask.mean(),mixed.mean(),atol=1e-14,rtol=0)
            return dict(full=x[0],test_mix=mixed,**{str(t):each[j] for j,t in enumerate(s.CUTS)}),per_mask
        def decompose(order):
            index=order[:,eligible]
            labels=np.where(index==s.ENC_PAD,0,y[m.starts[eligible,None]+np.where(index==s.ENC_PAD,0,index)])
            score=np.stack([values(x) for x in order])
            np.testing.assert_allclose(labels@m.discount/m.ideal[eligible],score,rtol=0,atol=6e-16)
            return score,labels
        pred,right=decompose(ranks)
        prior,left=decompose(ref)
        check=pd.read_csv(OUT/'full.csv').query("model=='following'").iloc[0]
        np.testing.assert_allclose(pred[0].mean(),check.ndcg,rtol=0,atol=1e-14)
        cand,masks=split(pred);base,oldmasks=split(prior)
        old=pd.read_csv(before.OUT/'paired.csv',dtype={'scenario':str}).query("reference=='v178' and model=='expensive'")
        oldrep=pd.read_csv(before.OUT/'replicates.csv').query("model=='expensive'")
        np.testing.assert_allclose(oldrep.ndcg,oldmasks,rtol=0,atol=1e-14)
        effects={};each={}
        for label,target in [('open',1),('contact',3)]:
            gap=(right==target).astype(float)-(left==target)
            d,e=split((gap@m.discount)*target/m.ideal[eligible])
            effects[label+'_delta']=d;each[label]=e
            effects[label+'_slots']=split(gap.sum(2))[0]
        np.testing.assert_allclose(masks-oldmasks,each['open']+each['contact'],rtol=0,atol=2e-15)
        pd.DataFrame(dict(model=NAME,replicate=np.arange(s.MASKS),ndcg=masks,v183=oldmasks,
                          delta=masks-oldmasks,opens=each['open'],contacts=each['contact'])).to_csv(OUT/'replicates.csv',index=False)
        strata=dict(all=np.ones(len(contact),bool),contact=contact,no_contact=~contact)
        summary=[];direct=[]
        for r in old.itertuples():
            key=r.scenario;where=strata[r.stratum]
            np.testing.assert_allclose(base[key][where].mean(),r.ndcg,atol=1e-14,rtol=0)
            delta=cand[key][where]-base[key][where]
            c=ci(delta,np.ones(len(delta)),cluster[where])
            common=dict(scenario=key,stratum=r.stratum,model=NAME,reference='v183',n=len(delta))
            summary.append(dict(**common,clusters=c['clusters'],ndcg=cand[key][where].mean(),reference_ndcg=r.ndcg,
                                delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],
                                wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
            act={k:(w[key][where].sum() if k.endswith('slots') else w[key][where].mean()) for k,w in effects.items()}
            np.testing.assert_allclose(act['open_delta']+act['contact_delta'],delta.mean(),rtol=0,atol=2e-15)
            direct.append(dict(**common,**act))
        table=pd.DataFrame(summary)
        table.to_csv(OUT/'paired.csv',index=False)
        pd.DataFrame(direct).to_csv(OUT/'actions.csv',index=False)
        receipt.update(eligible=int(eligible.sum()),eligible_with_contact=int(contact.sum()),
                       clusters=len(np.unique(cluster)),verified_aggregate_controls=True,
                       intervals='Cluster paired 95% intervals. Same 12 repeated masks. Prior tuning on the dates is not accounted for.')
        s.write_json(OUT/'audit.json',receipt)
        print(table.query("stratum=='all'").to_string(index=False),flush=True)
    s.measure(dst,dst/'shift109',work,OUT,observer=compare)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','measure'))
    cli.add_argument('--isolated',type=Path,default=Path('/tmp/scoring98'))
    cli.add_argument('--work',type=Path,default=Path('/tmp/gap98'))
    args=cli.parse_args();dst=args.isolated.resolve();work=args.work.resolve()
    assert dst!=s.PROJECT and (dst/'.isolated98').read_text()==str(work)
    scratch=OUT/'.scratch';scratch.mkdir(exist_ok=True,parents=True)
    if args.stage=='freeze':rules=load_rules()
    sys.path.insert(0,str(dst))
    import v107,v108,v109,v118
    for pkg in (v107,v108,v109,v118):
        pkg.__path__=[str(s.PROJECT/pkg.__name__)]
    if args.stage=='freeze':return freeze(dst,scratch,work,rules)
    measure(dst,scratch,work)
if __name__=='__main__':main()
