"""Small market clusters from historical co-exposure of distinct item IDs."""
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
import json,sys,time
from v240.build import ROOT,compile_engine,assemble,check_inputs,generate,folds,SCHEDULE,memory,sha
from v255.market import localize,CACHE,recipe as parent
OUT=ROOT/'results_v255/clusters/index'
LAYOUT=np.dtype([('n','u1'),('median','<f2'),('price','u1'),('strength','u1')])
assert LAYOUT.itemsize==5

def links(archive):
    # All historical categories together estimate market proximity. Each
    # listing contributes at most one unit of outgoing weight per market.
    ok=(archive['price']>0)&(archive['length']>0)
    market,code=np.unique(archive['location'][ok],return_inverse=True)
    _,item=np.unique(archive['id'][ok],return_inverse=True)
    n=len(market)
    pairs=np.unique(item.astype(np.int64)*n+code)
    del item,code,ok,_
    loc=pairs%n
    stock=np.bincount(loc,minlength=n)
    _,ids,d=np.unique(pairs//n,return_inverse=True,return_counts=True)
    common=d[ids]>1
    _,seq=np.unique(ids[common],return_inverse=True)
    values=1./np.sqrt(d[ids[common]]-1.)
    matrix=csr_matrix((values,(loc[common],seq)),shape=(n,len(_)))
    co=(matrix@matrix.T).toarray()
    np.fill_diagonal(co,0.)
    i,j=np.where(np.triu(co)>=5.-1.e-10)
    affinity=co[i,j]/np.sqrt(stock[i]*stock[j])
    # Greedy agglomeration in order of normalized overlap. At most four
    # markets per cluster prevents unbounded chains through large hubs.
    order=np.lexsort((j,i,-co[i,j],-affinity))
    roots=np.arange(n,dtype=np.int32)
    members=[{k} for k in range(n)]
    for k in order:
        a,b=roots[i[k]],roots[j[k]]
        if a==b or len(members[a])+len(members[b])>4:continue
        if a>b:a,b=b,a
        roots[list(members[b])]=a
        members[a].update(members[b])
        members[b].clear()
    sizes=np.bincount(roots,minlength=n)
    assert np.max(sizes)<=4 and (sizes[roots]>0).all()
    return market,roots,sizes[roots],dict(locations=n,clusters=int((sizes>0).sum()),
            edges=len(i),shared_listings=int((d>1).sum()),members=np.bincount(sizes[roots],minlength=5).tolist())

def estimate(engine,archive,target,key):
    market,cluster,width,info=links(archive)
    def remap(data):
        idx=np.searchsorted(market,data['location'])
        ix=np.minimum(idx,len(market)-1)
        missing=market[ix]!=data['location']
        data['location']=np.where(missing,len(market),cluster[ix])
        return (width[ix]>1)&~missing
    remap(archive)
    changed=remap(target)
    miss,_=localize(archive,target)
    x,counts=generate(engine,archive,target,key)
    assert not x[miss].any() and np.all(x[x[:,0]>=1,6]==1.)
    out=np.zeros(len(target),dtype=LAYOUT)
    out['n']=x[:,0]
    den=out['n']*2
    for j,k in [('price',10),('strength',16)]:
        out[j]=np.rint(x[:,k].astype(float)*den)
        np.testing.assert_array_equal(x[:,k],(out[j]/np.maximum(den,1)).astype(np.float16))
    out['median']=x[:,8]
    out['n']+=128*changed.astype(np.uint8)
    info.update(rows=len(target),linked=int(changed.sum()),reference=counts,
        coverage=int(((x[:,0]>=5)&changed).sum()))
    return out,info

def make(engine,train,target,key):
    h=SCHEDULE[key]
    if key!='0':
        values,info=estimate(engine,train[train['day']<h],target.copy(),key)
        return values,[info]
    # The market graph also excludes the D0 prediction fold.
    values=np.zeros(len(target),dtype=LAYOUT);details=[]
    group=folds(target)
    for k in [0,1]:
        t=target[group!=k]
        x,info=estimate(engine,t,target[group==k],key)
        values[group==k]=x
        details.append(info)
    return values,details

def path(key):return CACHE/f'clusters_{key}.npy'
def recipe():return dict(parent(),**{'v255/cluster_index.py':sha(ROOT/'v255/cluster_index.py')})
def read(key):
    m=json.loads((OUT/f'{key}.json').read_text())
    assert m['source']==recipe() and sha(path(key))==m['sha']
    return np.load(path(key),mmap_mode='r')

def main(keys):
    CACHE.mkdir(exist_ok=True,mode=0o700,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    engine=compile_engine()
    train_meta,paths=check_inputs('train')
    train=assemble('train',engine,paths)
    for key in keys:
        src,test=check_inputs('test') if key=='test' else (train_meta,paths)
        target=assemble('test',engine,test) if key=='test' else train[train['day']==int(4 if key=='gap' else key)]
        info=dict(key=key,rows=len(target),source=recipe(),training=train_meta,target=src)
        receipt=OUT/f'{key}.json'
        if receipt.is_file() and path(key).is_file():
            rec=json.loads(receipt.read_text())
            if all(rec.get(k)==v for k,v in info.items()) and rec['sha']==sha(path(key)):continue
        start=time.perf_counter()
        x,stats=make(engine,train,target,key)
        tmp=path(key).with_suffix('.part.npy')
        np.save(tmp,x)
        tmp.replace(path(key))
        info.update(sha=sha(path(key)),splits=stats)
        receipt.write_text(json.dumps(info,indent=2)+'\n')
        print(key,stats,round(time.perf_counter()-start,1),'sec peak MiB',memory(),flush=True)
        del x,target
if __name__=='__main__':main(sys.argv[1:] or ['0','1','2','3','4','gap'])
