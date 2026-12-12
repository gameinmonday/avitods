"""DeepSets peer pooling by a shared title detail beyond the words of the query."""
from v89.peer import net,WINDOWS,ROOT,write,digest,np,argparse,json
OUT=ROOT/'results_v94/word_pool'
SPEC={'primary':'peer','idea':'Choose within-query peers by one repeated title word beyond the query. Counts use distinct titles by row and are computed only in the current slate. For each seed choose the first, most frequent, or the most specific repeated extra detail. If no match, pool other offers with no qualifying detail. Use the frozen V2 word tables for the corresponding splits.',
      'windows':WINDOWS,'seeds':list(net.SEEDS),'epochs':[3,4],
      'controls':'V89 protocol. Equal shares of V2 and V94 in the one DeepSets component, replace it fully, or replace only the one model vote. Keep other downstream adjustments as for V89.',
      'gate':'Positive early, D3 3/5 parts, D4 and raw and shifted overall and late vs V81. Stress before release.'}
def peers(data,part):
    starts=data.starts[part];size=data.sizes[part]
    qtable,ttable=data.tables
    qid,tid=data.ids[part]
    ans=np.zeros((3,len(qid)),np.int32)
    for block in range(0,len(starts),2048):
        n=size[block:block+2048];lo=starts[block];hi=lo+n.sum()
        g=np.repeat(np.arange(len(n)),n)
        q=qtable[qid[lo:hi]]
        t=ttable[tid[lo:hi]]
        absent=(t>=2)&~(t[:,:,None]==q[:,None,:]).any(2)
        for j in range(1,t.shape[1]):
            absent[:,j]&=~(t[:,:j]==t[:,j:j+1]).any(1)
        row,col=np.where(absent)
        k=(g[row].astype(np.int64)<<32)+t[row,col]
        _,inv,num=np.unique(k,return_inverse=True,return_counts=True)
        cnt=num[inv];ok=(cnt>=2)&(cnt<=.7*n[g[row]])
        r,c,f=row[ok],col[ok],cnt[ok]
        left=np.zeros(t.shape,np.int32);left[r,c]=f
        good=left.max(axis=1)>0
        target=np.flatnonzero(good)
        for i,arr in enumerate([(left>0),left,np.where(left>0,-left,-100000)]):
            j=arr[target].argmax(axis=1)
            ans[i,lo+target]=t[target,j]
    return ans
def train(k):
    root=ROOT/WINDOWS[k]
    net.ROOT=ROOT if k=='day2' else root
    out=OUT/k;out.mkdir(parents=True,exist_ok=True);net.OUT=out
    mode='valid' if k=='late' else 'fold2' if k=='day2' else 'test'
    data=net.Split(mode)
    pool={part:peers(data,part) for part in data.location}
    for j,seed in enumerate(net.SEEDS):
        for part in data.location:data.location[part]=pool[part][j]
        net.fit_seed(data,seed,4,[3,4])
        print(k,seed,'done',flush=True)
    result=net.combine(data,[3,4])
    np.save(out/'pred.npy',result)
    write(out/'run.json',dict(coverage={part:float(np.mean(x[0]>0)) for part,x in pool.items()},stage=k,
              active_train=len(data.active),predicted=len(result),sha256=digest(out/'pred.npy')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('steps',nargs='+',choices=list(WINDOWS)+['freeze'])
    for k in p.parse_args().steps:
        design=dict(SPEC,sha256=digest(ROOT/'v94/word_pool.py'),parent_sha256=digest(ROOT/'v2/neural_deepset.py'))
        if k=='freeze':
            write(OUT/'training.json',design)
        else:
            assert design==json.loads((OUT/'training.json').read_text())
            train(k)
