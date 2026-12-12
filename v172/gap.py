"""V172 D0-only fit and full-history D4 gate. Replay masked D4 only on a positive gate."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
from v171 import gap as old
from v171.gap import s,np,pd,restore146,restore150,restore161

OUT=s.PROJECT/'results_v172/gap'
NAMES=('average','short','fade')
PREVIOUS=old.OUT/'.scratch'


def read(dst,work,part,day):
    rows=np.load(work/f'provenance/{part}_rows.npy')
    days=np.load(s.PROJECT/'cache/day_train.npy',mmap_mode='r')
    np.testing.assert_array_equal(rows,np.flatnonzero(days==day))
    group=np.load(dst/f'cache/g_{part}.npy')
    starts=np.r_[0,1+np.flatnonzero(np.diff(group))]
    sizes=np.diff(np.r_[starts,len(group)])
    item=np.load(dst/f'cache/item_{part}.npy')
    np.testing.assert_array_equal(item,np.arange(len(group))-np.repeat(starts,sizes))
    np.testing.assert_array_equal(item,np.load(s.PROJECT/'cache/item_train.npy',mmap_mode='r')[rows])
    b=SimpleNamespace(starts=starts,sizes=sizes,d=SimpleNamespace(name=str(day),rows=rows,item=item,group=group))
    a=np.load(dst/f'cache/X_{part}.npy',mmap_mode='r')
    assert len(group)==len(rows)==len(a) and np.all(np.load(dst/f'cache/day_{part}.npy')==day)
    return b,a


def validate(dst,scratch,work):
    from v172.seeds import models,ensemble,combine,SEEDS,r
    from v161.vintage import changes as vintage
    r.torch.set_num_threads(1)
    r.torch.set_num_interop_threads(1)
    r.torch.use_deterministic_algorithms(True)
    prev=json.loads((PREVIOUS/'history.json').read_text())
    assert prev['prediction_days']==[4] and prev['fit']['dates']==[0]
    for name,h in prev['inputs'].items():assert s.sha(dst/name)==h
    for name,h in prev['source'].items():assert s.sha(s.PROJECT/name)==h
    assert prev['modifiers_sha256']==s.sha(r.WORDS/'train_modifiers.npy')
    assert prev['adjustments']==s.sha(PREVIOUS/'adjustments.npz')
    assert 'target' not in pd.read_csv(dst/'data/test.csv.gz',nrows=0).columns
    train,x=read(dst,work,'train',0)
    pairs=r.pairs(train,x)
    nets=models([r.examples(pairs)])
    hashes=[hashlib.sha256(b''.join(w.detach().numpy().tobytes() for w in net.parameters())).hexdigest() for net in nets]
    ref=json.loads((s.PROJECT/'results_v169/gap/.scratch/history.json').read_text())['fit']
    assert ref['dates']==[0] and ref['weights_sha256']==hashes and ref['seeds']==SEEDS and len(set(hashes))==7
    assert ref['pairs']==len(pairs.row) and ref['slates']==len(np.unique(pairs.slate[pairs.total>1]))
    assert hashes[0]==prev['fit']['weights_sha256']
    del train,x,pairs
    print('Verified D0 weights for seven networks',flush=True)
    b,a=read(dst,work,'test',4)
    arrays={};counts={}
    with np.load(PREVIOUS/'adjustments.npz') as frozen:
        for cut in s.CUTS:
            x=a.copy()
            x[(x[:,8]>0)&(x[:,10]<cut),8]=0
            arrays[f'repeated_{cut}']=frozen[f'repeated_{cut}']
            np.testing.assert_array_equal(vintage(x)['repeated'],arrays[f'repeated_{cut}']/100.)
            d=r.pairs(b,x)
            assert (x[d.source,8]>0).all()
            left=[];right=[]
            for seed,delta in ensemble(b,x,d,nets):
                if seed==SEEDS[0]:
                    for name,v in delta.items():np.testing.assert_array_equal(v,frozen[f'{name}_{cut}'])
                left.append(delta['specific'])
                right.append(delta['recent'])
            result=combine(left,right)
            assert tuple(result)==NAMES
            counts[str(cut)]=dict(anchors=len(d.length),pairs=len(d.row))
            for k,v in result.items():
                assert np.isfinite(v).all() and not v[x[:,8]>0].any()
                assert abs(v).max()<=.09*1.25+1.e-15
                if k=='short' and cut>=48:assert not v.any()
                arrays[f'{k}_{cut}']=v
                counts[str(cut)][k]=int((v!=0).sum())
            print('D4 on cutoff',cut,counts[str(cut)],flush=True)
    file=scratch/'adjustments.npz'
    np.savez_compressed(file,**arrays)
    receipt=dict(fit=ref,prediction_days=[4],counts=counts,modifiers_sha256=prev['modifiers_sha256'],
        inputs=prev['inputs'],source=prev['source']|{p:s.sha(s.PROJECT/p) for p in ('v169/seeds.py','v172/seeds.py','v172/gap.py')},
        adjustments=s.sha(file),v171_adjustments=prev['adjustments'],first_seed_matched_every_cutoff=True)
    s.write_json(scratch/'history.json',receipt)


def full(dst,scratch,work):
    from evaluate import PreparedNDCG
    from v27.uncertainty import ci
    receipt=json.loads((scratch/'history.json').read_text())
    assert receipt['adjustments']==s.sha(scratch/'adjustments.npz')
    lock=json.loads((PREVIOUS/'trial.json').read_text())
    assert lock['base_full_sha256']==s.sha(PREVIOUS/'base_full.npy')
    assert lock['fit_dates']==[0] and lock['verified_v161_rankings']==61
    b,a=read(dst,work,'test',4)
    z=np.load(PREVIOUS/'base_full.npy',mmap_mode='r')
    encoder=PreparedNDCG(b.d.group,b.d.item,np.zeros(len(z),np.int8))
    r118=np.load(dst/'shift118/intermittent.npy',mmap_mode='r')
    r146=restore146(dst,r118)
    r150=restore150(dst,r146)
    r161=restore161(dst,r150)
    np.testing.assert_array_equal(s.top_tens(encoder,z),r161[0])
    ranks=dict(v161=r161[0],v150=r150[0],v146=r146[0],
               v109=np.load(dst/'shift109/veto.npy',mmap_mode='r')[0],
               blend99=np.load(dst/'shift109/plain.npy',mmap_mode='r')[0])
    with np.load(scratch/'adjustments.npz') as arrays:
        for k in NAMES:ranks[k]=s.top_tens(encoder,z+arrays[f'{k}_0'])
    with np.load(PREVIOUS/'adjustments.npz') as frozen:
        for k in old.NAMES:
            ranks[k]=s.top_tens(encoder,z+frozen[f'{k}_0'])
    # Labels are attached only after all rankings have been frozen.
    audit=json.loads((dst/'shift109/frozen.json').read_text())
    assert s.sha(dst/'gap_scores/clusters.npy')==audit['cluster_sha256']
    y=np.load(s.PROJECT/'cache/y_train.npy',mmap_mode='r')[b.d.rows]
    m=PreparedNDCG(b.d.group,b.d.item,y)
    valid=m.ideal>0
    contact=np.maximum.reduceat(y,b.starts)[valid]==3
    assert valid.sum()==6397 and contact.sum()==281
    cluster=np.load(dst/'gap_scores/clusters.npy')[valid]
    strata=dict(all=np.ones(len(contact),bool),contact=contact,no_contact=~contact)
    def score(top):
        idx=top[valid];ok=idx!=s.ENC_PAD
        hits=y[b.starts[valid,None]+np.where(ok,idx,0)]*ok
        return (hits@m.discount)/m.ideal[valid],hits
    pred={name:score(top) for name,top in ranks.items()}
    archived=pd.read_csv(old.OUT/'paired.csv',float_precision='round_trip')
    for row in archived.query("scenario=='full'").itertuples():
        if row.reference not in pred:continue
        mask=strata[row.stratum]
        np.testing.assert_allclose([pred[row.model][0][mask].mean(),pred[row.reference][0][mask].mean()],
                                    [row.ndcg,row.reference_ndcg],rtol=0,atol=2e-15)
    rows=[];actions=[]
    for name in NAMES:
        result,right=pred[name]
        for ref in ('v161','v150','v146','v109','blend99'):
            baseline,left=pred[ref]
            for label,mask in strata.items():
                data=dict(scenario='full',stratum=label,model=name,reference=ref,n=int(mask.sum()))
                d=(result-baseline)[mask]
                def stats(x):return ci(x,np.ones(len(x)),cluster[mask])
                st=stats(d)
                rows.append(dict(**data,clusters=st['clusters'],ndcg=result[mask].mean(),reference_ndcg=baseline[mask].mean(),
                    delta=st['mean'],low95=st['ci95'][0],high95=st['ci95'][1],wins=int((d>1e-14).sum()),losses=int((d< -1e-14).sum())))
                effect=data.copy()
                for target,key in ((1,'open'),(3,'contact')):
                    new=right[mask]==target;old_actions=left[mask]==target
                    obs=((new.astype(float)-old_actions)@m.discount)*target/m.ideal[valid][mask]
                    st=stats(obs)
                    effect.update({key+'_delta':st['mean'],key+'_delta_low95':st['ci95'][0],key+'_delta_high95':st['ci95'][1],
                                   key+'_in':int((new&~old_actions).sum()),key+'_out':int((old_actions&~new).sum())})
                np.testing.assert_allclose(effect['open_delta']+effect['contact_delta'],d.mean(),rtol=0,atol=2e-15)
                actions.append(effect)
    scores=pd.DataFrame(rows)
    scores.to_csv(OUT/'paired.csv',index=False)
    pd.DataFrame(actions).to_csv(OUT/'actions.csv',index=False)
    results=scores.query("reference=='v161' and stratum=='all'")
    proceed=bool((results.delta>1.e-14).any())
    s.write_json(OUT/'audit.json',dict(history=receipt,primary='average',eligible=int(valid.sum()),eligible_with_contact=int(contact.sum()),
        design='V172 compared against frozen V161 full D0-to-D4 scores from V171. All seven D0 networks verified against V169. No masked simulation when all three full-history gains are nonpositive. Historical dates reused.',
        v161_full=lock['base_full_sha256'],matched_v171_metrics=True,run_masked=proceed,
        intervals='Paired 95% cluster intervals by full-history repeat graph. Individual action deltas use the same full IDCG. In and out count changes at each rank.'))
    print(results.to_string(index=False,float_format='%.10f'.__mod__))
    print('Proceed to masks',proceed,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('validate','full','freeze','measure'))
    cli.add_argument('--isolated',type=Path,default=Path('/tmp/scoring98'))
    cli.add_argument('--work',type=Path,default=Path('/tmp/gap98'))
    args=cli.parse_args();dst=args.isolated.resolve();work=args.work.resolve()
    assert dst!=s.PROJECT and (dst/'.isolated98').read_text()==str(work)
    scratch=OUT/'.scratch';scratch.mkdir(exist_ok=True,parents=True)
    if args.stage=='validate':return validate(dst,scratch,work)
    if args.stage=='full':return full(dst,scratch,work)
    if args.stage=='freeze':
        assert json.loads((OUT/'audit.json').read_text())['run_masked']
    sys.path.insert(0,str(dst))
    import v107,v108,v109,v118
    for pkg in (v107,v108,v109,v118):
        pkg.__path__=[str(s.PROJECT/pkg.__name__)]
    with patch.multiple(old,NAMES=NAMES,OUT=OUT):
        if args.stage=='freeze':
            old.freeze(dst,scratch,work)
            plan=json.loads((scratch/'trial.json').read_text())
            assert plan['base_full_sha256']==s.sha(PREVIOUS/'base_full.npy')
            plan['primary']='average'
            s.write_json(scratch/'trial.json',plan)
        else:
            old.measure(dst,scratch,work)
            report=json.loads((OUT/'audit.json').read_text())
            report['design']='V172 seven initialization means on D0-only pair training. Verified V171 first seed at each cutoff and all V161 control rankings. Reused dates.'
            s.write_json(OUT/'audit.json',report)


if __name__=='__main__':
    main()
