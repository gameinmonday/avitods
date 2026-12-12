"""Run inside the isolated directory only. Persist all label-free predictions before scoring."""
import argparse,json,numpy as np
from v19.bench import ROOT,write,digest
def prepare():
    from v31.intent import encode_raw
    from v45.catalog import prepare as catalogue
    from v58.reach import build
    encode_raw('test')
    catalogue('test')
    build('test')
    print('D0 catalogue built. All day 4 title features ready.',flush=True)
def predict(routing=False):
    from v27 import uncertainty as u
    from v22 import neural_strength
    from v30.fresh import signals
    from v39.rewrite import variants as rewrite
    from v40.implicit import variants as implicit
    from v45.catalog import variants as catalogue
    from v59.rediscovery import signal
    from v67.vote import swap
    from v81.window import changes
    net=ROOT/'gap_networks'
    pp=[np.load(net/f'{seed}.npy') for seed in [20262,67031,67049]]
    score=pp[0][:,1]+3*pp[0][:,2]
    np.save(ROOT/'v6/tiny/pred_test.npy',score)
    b=u.Boundary('test',labels=False)
    assert b.d.y is None
    a=u.array(b)
    base=b.predict(.25)[0]
    np.testing.assert_array_equal(base,swap(b,b.v12,pp[:1],1))
    v22,features,names=u.make(b)
    coef=json.loads((ROOT/'results_v23/contrast/day2.json').read_text())
    assert list(coef)==['gap',*names]
    v23=u.linear_predict(v22,features,np.array(list(coef.values())))
    d=neural_strength.read('test')
    model,sha=u.ckpt(2)
    m,meta=neural_strength.predict(d,model)
    offer=u.components(a,u.array(b,'offer_shape','v2/cache'))
    np.testing.assert_array_equal(d.v21+offer['bulk']+offer['revisit'],v22)
    v25=m+offer['bulk']+offer['revisit']
    early=signals(a)['fresh']+rewrite(b,a,base)['retain']+implicit(b,a,base)['implicit']
    catalog=catalogue(b,a,base)['catalog']
    availability=signal(b,a)['affordable']
    change=swap(b,b.v12,[np.mean(pp,axis=0)],1)-base
    budget,old_budget=changes(b.d.group,a)
    norm=np.load(net/'85.npy').astype(float);ctrl=np.load(net/'86.npy').astype(float)
    ss=dict(v3=b.d.incumbent,v6=score,v85=norm[:,0]*norm[:,1],v86=ctrl[:,0]*(1+2*ctrl[:,1]),
        blend99=b.blend99,v15=base,v21=d.v21,v22=v22,v23=v23,v25=v25)
    branches=[('rules',v22),('linear',v23),('neural',v25)]
    if routing:
        locked=json.loads((ROOT/'v98/weights.json').read_text())
        assert list(locked['coefs'])==['gap',*names]
        assert digest(ROOT/'results_v27/domain/test.npy')==locked['domain']['test_sha256']
        v24=u.linear_predict(v22,features,np.array(list(locked['coefs'].values())))
        odds=np.load(ROOT/'results_v27/domain/test.npy')
        pick=odds[b.d.group]<1
        assert pick[b.starts].sum()==locked['domain']['odds_below_1_test']
        v27=np.where(pick,v24,v25)
        ss.update(v24=v24,v27=v27)
        branches.extend([('tilted',v24),('routed',v27)])
    for k,z in branches:
        s=z+early+catalog
        prior=s+availability
        v67=prior+change
        ss.update({k+'_45':s,k+'_59':prior,k+'_67':v67,k+'_79':v67+old_budget,k+'_81':v67+budget['two_days']})
    out=ROOT/('routed_scores' if routing else 'gap_scores');out.mkdir(exist_ok=True)
    from v20.recent import previous
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    prev,valid,_=previous(b,a)
    ix=np.repeat(np.arange(len(b.starts)),b.sizes)
    sparse=csr_matrix((np.ones(valid.sum(),np.int8),(ix[valid],ix[prev[valid]])),shape=(len(b.starts),len(b.starts)))
    _,component=connected_components(sparse,directed=False)
    np.save(out/'clusters.npy',component)
    hashes={}
    for name,x in ss.items():
        assert np.isfinite(x).all() and x.shape==(646811,)
        p=out/f'{name}.npy';np.save(p,x);hashes[name]=digest(p)
    if routing:
        old=json.loads((ROOT/'gap_scores/predictions.json').read_text())['files']
        assert len(old)==25 and all(hashes[k]==h for k,h in old.items())
        assert len(hashes)==37
    write(out/'predictions.json',dict(files=hashes,through_day0_sha256=sha,neural=meta))
    print('frozen',len(hashes),'score arrays',flush=True)
if __name__=='__main__':
    assert (ROOT/'.isolated98').is_file()
    mode=argparse.ArgumentParser();mode.add_argument('stage',choices=['predict','prepare','route'])
    stage=mode.parse_args().stage
    if stage=='prepare':prepare()
    else:predict(stage=='route')
