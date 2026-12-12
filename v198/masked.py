"""Use V200 continuous V183 D0→4 scores. Check 61 prior rankings before evaluating candidate gains."""
from types import SimpleNamespace as NS
from pathlib import Path
import json
from v200.masks import CACHE,OUT as SCORE_DIR,sha
from v183.gap import s,references
from v186.context import ROOT,np,pd,PreparedNDCG,ci,original,write
from v198.policy import Policy

def previous(dst):
    archive=ROOT/'results_v183/gap/.scratch'
    recipe=json.loads((archive/'trial.json').read_text())
    assert recipe['fit_dates']==[0] and recipe['score_dates']==[4]
    assert recipe['files']['expensive']==sha(archive/'expensive.npz')
    _,tops=references(dst)
    with np.load(archive/'expensive.npz') as data:
        tops.reshape(-1,10)[data['slots']]=data['ranks']
    return tops

def freeze(policy,dst,work,out):
    info=json.loads((SCORE_DIR/'gap.json').read_text())
    assert info['source']==sha(ROOT/'v200/masks.py')
    assert info['sha']==sha(CACHE/'gap.npy') and info['order']==[0]+list(s.CUTS)*s.MASKS
    scores=np.load(CACHE/'gap.npy',mmap_mode='r')
    rows=np.load(work/'provenance/test_rows.npy')
    np.testing.assert_array_equal(rows,np.flatnonzero(np.load(ROOT/'cache/day_train.npy',mmap_mode='r')==4))
    a=np.load(dst/'cache/X_test.npy',mmap_mode='r')
    g=np.load(dst/'cache/g_test.npy')
    item=np.load(dst/'cache/item_test.npy')
    np.testing.assert_array_equal(item,np.load(ROOT/'cache/item_train.npy',mmap_mode='r')[rows])
    np.testing.assert_array_equal(g,np.unique(np.load(ROOT/'cache/g_train.npy',mmap_mode='r')[rows],return_inverse=True)[1])
    enc=PreparedNDCG(g,item,np.zeros_like(item))
    b=NS(starts=enc.starts,sizes=enc.sizes,d=NS(group=g,item=item,name='4',rows=rows))
    ref=previous(dst)
    heads=np.stack([np.load(work/f'gap_networks/{i}.npy') for i in [20262,67031,67049]])
    assert heads.shape==(3,len(rows),3)
    assert len(scores)==len(ref)==1+s.MASKS*len(s.CUTS)
    assert np.isfinite(scores).all()
    for i,base in enumerate(scores):
        np.testing.assert_array_equal(s.top_tens(enc,base),ref[i])
    print('verified all 61 archived V183 rankings',flush=True)
    tops={k:ref.copy() for k in policy.names}
    for cutoff in s.CUTS:
        aa=a.copy()
        aa[(aa[:,8]>0)&(aa[:,10]<cutoff),8]=0
        state,take=policy.prepare(b,aa,cutoff)
        active=np.logical_or.reduceat(take,b.starts)
        ix=np.flatnonzero(np.repeat(active,b.sizes))
        sizes=b.sizes[active]
        sub=NS(sizes=sizes,starts=sizes.cumsum()-sizes,d=NS(group=g[ix],item=item[ix],name='4',rows=rows[ix]))
        sm=PreparedNDCG(g[ix],item[ix],np.zeros(len(ix)))
        subset=aa[ix]
        prob=heads[:,ix,:]
        for i in np.flatnonzero(np.array(info['order'])==cutoff):
            result=policy.predict(sub,subset,scores[i,ix],state,prob,ix)
            assert list(result)==policy.names
            for k,v in result.items():
                assert np.isfinite(v).all() and len(v)==len(ix)
                tops[k][i,active]=s.top_tens(sm,v)
                if policy.preserve_ten:
                    np.testing.assert_array_equal(np.sort(tops[k][i],axis=1),np.sort(ref[i],axis=1))
            if i==0:
                full=policy.predict(b,aa,scores[i],state,heads,np.arange(len(g)))
                for k,v in full.items():np.testing.assert_array_equal(s.top_tens(enc,v),tops[k][i])
        print('predictions frozen at',cutoff,'hours',int(active.sum()),'active slates',flush=True)
    scratch=out/'.scratch';scratch.mkdir(exist_ok=True,parents=True)
    check={}
    for k,v in tops.items():
        changed=np.flatnonzero(np.any(v!=ref,axis=2))
        dest=scratch/f'{k}.npz'
        np.savez_compressed(dest,slots=changed,ranks=v.reshape(-1,10)[changed])
        check[k]=sha(dest)
    paths=['v198/masked.py','v200/masks.py','v183/gap.py',*policy.sources]
    write(out/'recipe.json',dict(primary=policy.names[0],verified_v183_rankings=len(ref),fit_dates=[0],evaluation_day=4,
        files=check,preserve_ten=policy.preserve_ten,source_sha256={k:sha(ROOT/k) for k in paths},scores_sha256=info['sha'],
        cutoffs=list(s.CUTS),masks=s.MASKS,weights=s.SHARES.tolist(),rules='Calculate V183 and candidate rankings with censored views. Compare the same eligible day 4 searches under every cutoff. For each mask average over cutoff frequencies. For test_mix, average over the masks within query before paired intervals. Dates reused.'))

def measure(policy,dst,work,out):
    receipt=json.loads((out/'recipe.json').read_text())
    assert receipt['verified_v183_rankings']==61
    rows=np.load(work/'provenance/test_rows.npy')
    y=np.load(ROOT/'cache/y_train.npy',mmap_mode='r')[rows].astype(int)
    gm=np.load(ROOT/'cache/g_train.npy',mmap_mode='r')[rows]
    item=np.load(dst/'cache/item_test.npy')
    m=PreparedNDCG(gm,item,y)
    eligible=m.ideal>0
    z=m.ideal[eligible]
    assert len(z)==6397
    grp=original().set_index('query_index').loc[m.group_ids[eligible],'component'].to_numpy()
    strata=np.maximum.reduceat(y,m.starts)[eligible]==3
    assert len(np.unique(grp))==3623 and strata.sum()==281
    def split(t):
        values=t[1:].reshape(s.MASKS,len(s.CUTS),len(z))
        masks=np.einsum('x,txy->ty',s.SHARES,values)
        return dict(full=t[0],test_mix=masks.mean(axis=0),**{str(c):values[:,i].mean(0) for i,c in enumerate(s.CUTS)}),masks.mean(1)
    def score(order):
        loc=order[:,eligible]
        target=np.where(loc==s.ENC_PAD,0,y[m.starts[eligible,None]+np.where(loc==s.ENC_PAD,0,loc)])
        val=(target@m.discount)/z
        contacts=(3*(target==3)@m.discount)/z
        return dict(ndcg=val,contact_delta=contacts,open_delta=val-contacts,contact_slots=(target==3).sum(2),open_slots=(target==1).sum(2))
    ref=previous(dst)
    raw=score(ref)
    base,reps=split(raw['ndcg'])
    prev=ROOT/'results_v183/gap'
    old=pd.read_csv(prev/'paired.csv',dtype={'scenario':str}).query("reference=='v178' and model=='expensive'")
    old_reps=pd.read_csv(prev/'replicates.csv').query("model=='expensive'").sort_values('replicate')
    np.testing.assert_allclose(reps,old_reps.ndcg,rtol=0,atol=2e-15)
    strata=dict(all=np.ones(len(z),bool),contact=strata,no_contact=~strata)
    for x in old.itertuples():
        np.testing.assert_allclose(x.ndcg,base[x.scenario][strata[x.stratum]].mean(),rtol=0,atol=2e-15)
    archive=pd.read_csv(out/'full.csv').set_index('model')
    summary=[];direct=[];replicates=[]
    for k in policy.names:
        t=ref.copy()
        path=out/'.scratch'/f'{k}.npz'
        assert receipt['files'][k]==sha(path)
        with np.load(path) as x:t.reshape(-1,10)[x['slots']]=x['ranks']
        values=score(t)
        scores,single=split(values['ndcg'])
        effects={name:split(values[name]-raw[name]) for name in values if name!='ndcg'}
        for i,delta in enumerate(single-reps):
            replicates.append(dict(model=k,replicate=i,ndcg=single[i],v183=reps[i],delta=delta,
                                   **{key:val[1][i] for key,val in effects.items()}))
        np.testing.assert_allclose(scores['full'].mean(),archive.loc[k,'ndcg'],rtol=0,atol=2e-15)
        for scenario,o in scores.items():
            f=o-base[scenario]
            np.testing.assert_allclose(f,effects['open_delta'][0][scenario]+effects['contact_delta'][0][scenario],rtol=0,atol=2e-15)
            for tag,where in strata.items():
                query_delta=f[where]
                conf=ci(query_delta,np.ones(len(query_delta)),grp[where])
                key=dict(model=k,reference='v183',scenario=scenario,stratum=tag,n=len(query_delta))
                summary.append(dict(**key,clusters=conf['clusters'],ndcg=o[where].mean(),reference_ndcg=base[scenario][where].mean(),
                    delta=conf['mean'],low95=conf['ci95'][0],high95=conf['ci95'][1],wins=int((query_delta>1e-14).sum()),losses=int((query_delta< -1e-14).sum())))
                action=dict(key)
                for name,pair in effects.items():
                    v=pair[0][scenario][where]
                    if name.endswith('_slots'):
                        action[name]=v.sum()
                        if policy.preserve_ten:assert not v.any()
                    else:action[name]=v.mean()
                direct.append(action)
    table=pd.DataFrame(summary)
    table.to_csv(out/'paired.csv',index=False)
    pd.DataFrame(direct).to_csv(out/'actions.csv',index=False)
    pd.DataFrame(replicates).to_csv(out/'replicates.csv',index=False)
    print(table.query("stratum=='all' and scenario in ['full','test_mix']").to_string(index=False))
def run(policy,dst=Path('/tmp/scoring98'),work=Path('/tmp/gap98')):
    out=ROOT/f'results_v{policy.num}/gap'
    assert (dst/'.isolated98').read_text()==str(work)
    freeze(policy,dst,work,out)
    measure(policy,dst,work,out)
if __name__=='__main__':run(Policy())
