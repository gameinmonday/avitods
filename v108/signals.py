"""Generate label-free micro inputs with previous displays strictly earlier on the same date."""
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
from v19.bench import ROOT,write,digest
from evaluate import group_starts
from v20.recent import previous,correction
from v21.fatigue import additions
from v30.fresh import signals
from v102.burst import effects
from v19.offer import components
OUT=ROOT/'results_v108/behavior'
def block(part,ix,g,a,sh):
    rows=a[ix];shape=sh[ix]
    starts=group_starts(g[ix]);sizes=np.diff(np.r_[starts,len(ix)])
    assert np.array_equal(sizes,np.bincount(g)[g[ix][starts]])
    d=SimpleNamespace(rows=ix,group=g[ix],name=part)
    b=SimpleNamespace(starts=starts,sizes=sizes,d=d)
    prev,valid,t=previous(b,rows)
    delta=correction(b,rows,prev,valid,t)
    selective=additions(rows,prev,valid,delta)[2]
    offer=components(rows,shape)
    count=np.repeat(np.add.reduceat(valid.astype(float),starts)/sizes,sizes)
    scale=np.log((rows[:,0]+.001)/(rows[prev,0]+.001))
    sec=np.expm1(np.nan_to_num(shape[:,0],nan=11))*60.
    value=effects(rows,shape)
    price=rows[:,1];median=rows[:,13]
    data=dict(seen_earlier=valid,repeat_share=count,time_strength=-delta,selective=-selective,
       repeat_time=np.where(valid,np.log1p(t.clip(0,3600))/4.-1,0),repeated_twice=valid&valid[prev],
       pctr_drift=np.where(valid,scale,0),pctr_absolute=np.where(valid,np.abs(scale),0),
       pctr_rank_before=np.where(valid,rows[prev,16]-.5,0),bulk=-3*offer['bulk'],
       tied=sec==0,burst=-3*value['different'],published_recently=signals(rows)['fresh']*5.,
       revisit=4*offer['revisit'],same_budget=(price==median)&(price>0),
       price_round=shape[:,4]/2.,same_price_batch=shape[:,13],nearest_log_price_gap=shape[:,10])
    return list(data),np.nan_to_num(np.stack(list(data.values()),axis=1).clip(-3,3),nan=0).astype('float16')
def prepare(part,half=False):
    assert not half or part=='train'
    arr=lambda k:np.load(ROOT/f'cache/{k}_{part}.npy',mmap_mode='r')
    g=arr('g');d=arr('day');a=arr('X');sh=np.load(ROOT/f'v2/cache/offer_shape_{part}.npy',mmap_mode='r')
    name='half' if half else part
    indices=[np.load(ROOT/f'results_all_days/work/day0_fold{i}/split/test_rows.npy') for i in [0,1]] if half else [np.flatnonzero(d==k) for k in np.unique(d)]
    checked=np.zeros(len(g),np.uint8)
    mat=None
    for ix in indices:
        header,z=block(part,ix,g,a,sh)
        checked[ix]+=1
        if mat is None:
            names=header;mat=np.zeros((len(g),z.shape[1]),np.float16)
        assert names==header
        mat[ix]=z
    np.testing.assert_array_equal(checked,(d==0 if half else np.ones(len(g))))
    path=OUT/f'inputs_{name}.npy'
    OUT.mkdir(exist_ok=True,parents=True)
    if half:mat=mat[d==0]
    np.save(path,mat)
    write(OUT/f'inputs_{name}.json',dict(rows=len(mat),sha256=digest(path),columns=names,active_counts=np.count_nonzero(mat,axis=0).tolist()))
    print('prepared',name,mat.shape,flush=True)
def extend(data,part):
    import json
    path=OUT/f'inputs_{part}.npy'
    info=json.loads(path.with_suffix('.json').read_text())
    assert digest(path)==info['sha256']
    extra=np.load(path,mmap_mode='r')
    if part=='half':
        x=np.zeros((len(data.group),len(info['columns'])),np.float16)
        x[data.day==0]=extra;extra=x
    return replace(data,x=np.column_stack((data.x,extra)),names=list(data.names)+info['columns'])
if __name__=='__main__':
    prepare('train',True)
    prepare('train')
    prepare('test')
