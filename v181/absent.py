"""Retrieve new alternatives with a prior viewed item missing from the current slate."""
from types import SimpleNamespace as NS
from v180.context import current,trial,write,digest,np,pd,ROOT,against,edge,heads,torch
from v168.recover import fit,examples,pairs,WORDS
from v171.contrast import controls,individual
from v118.trajectory import keys,links,previous

OUT=ROOT/'results_v181/absent'
NAMES=['absent','exact','context']
SPEC=dict(primary='absent',anchor='V178 veto',sources={p:digest(ROOT/p) for p in [
    'v20/recent.py','v118/trajectory.py','v129/prior.py','v168/recover.py',
    'v171/contrast.py','v178/edge.py','v180/context.py','v31/intent.py']},
    hypothesis='Use the learned retrieval contrast for a pre-viewed item missing from the current candidates. Require consistent earlier history and a novel modifier shared with an eligible new offer in this slate.',
    clock='Same day only. V118 requires at least two common listings with strictly greater age, 2 to 1800 seconds apart, within 20 seconds of one another. Each source was viewed strictly before the earlier slate. Require category time growing by that delay within 90 seconds. Verify location, category, histories and budget. These are proxy links.',
    fit='Same 216 parameter V168 net. Only past-view flags from earlier dates. Freeze at D2 for both later days. D0 is unchanged. Use the 128 parameter pair head only.',
    rule='Append one missing anchor to a copy of the current slate. Estimate the centered pair head from that anchor, subtract the mean for up to eight current controls. Apply V171 aggregation to matched unseen rows. Restrict each anchor to those with a new shared title modifier, then V178 veto on the proposed reordering versus the previous V178 output.',
    controls='exact changes only matching rows sharing that modifier. context removes the modifier requirement but retains historical and temporal restrictions.',
    gate='Positive early, D3 winning 3 of 5 parts, D4, pooled, late, weighted pooled and late versus V178. Review direct contact actions separately. Reused dates.')

def collect(b,a,pointers=None,item=None):
    raw='test' if b.d.name=='test' else 'train'
    day=np.load(ROOT/f'cache/day_{raw}.npy',mmap_mode='r')[b.d.rows]
    if item is None:item=keys(raw)[b.d.rows]
    if pointers is None:pointers=previous(b,a)
    row,parent,lag,support=links(b,a,*pointers)
    prev,ok,elapsed=pointers
    same=ok&(row[prev]==parent[row])&(elapsed>=2)&(elapsed<=1800)&(a[:,4]==a[prev,4])
    same&=(a[:,9]==a[prev,9])&(a[:,8]==a[prev,8])
    assert np.all(item[same]==item[prev[same]]) and np.all(day[same]==day[prev[same]])
    assert np.all(a[same,2]>a[prev[same],2])
    assert np.all(abs(elapsed[same]-lag[row[same]])<=10.+1.e-10)
    np.testing.assert_array_equal(np.add.reduceat(same.astype(int),b.starts),support)
    assert np.all(support[parent>=0]>=2)
    seen=(a[:,8]>0)&(a[:,7]>0)&np.isfinite(a[:,10])&(a[:,10]>0)&(a[:,9]>0)&(a[:,13]>0)&np.isfinite(a[:,12])
    has=np.logical_or.reduceat(seen,b.starts)
    mods=np.load(WORDS/f'{raw}_modifiers.npy',mmap_mode='r')[b.d.rows]
    sources=[];groups=[];valid=[];words=[]
    for j in np.flatnonzero((parent>=0)&has[parent]):
        i=parent[j]
        q=b.starts[j]+np.arange(b.sizes[j])
        h=b.starts[i]+np.arange(b.sizes[i])
        src=h[seen[h]&~np.isin(item[h],item[q])]
        if not len(src):continue
        assert np.all(day[src]==day[q[0]]) and lag[j]>=2 and lag[j]<=1800
        known=mods[q[a[q,8]>0]].ravel()
        for s in src:
            ok=(a[q,8]==0)&(a[q,7]==a[s,7])&(a[q,9]==a[s,9])&(a[q,13]==a[s,13])
            ok&=(a[q,3]==a[s,3])&(a[q,4]==a[s,4])
            dt=(a[q,12].astype(float)-float(a[s,12]))*3600.
            ok&=(dt>0)&(np.abs(dt-lag[j])<=90.)
            if not ok.any():continue
            terms=mods[s]
            novel=terms[(terms>0)&~np.isin(terms,known)]
            exact=ok&np.isin(mods[q],novel).any(1)
            sources.append(s);groups.append(j);valid.append(ok);words.append(exact)
    ix=np.array(sources,dtype=int);g=np.array(groups,dtype=int)
    flat=lambda x:np.concatenate(x) if x else np.empty(0,bool)
    return NS(src=ix,g=g,lag=lag[g],valid=flat(valid),word=flat(words),links=int((parent>=0).sum()))

def rows_of(b,g):
    n=b.sizes[g]
    return np.repeat(b.starts[g]-n.cumsum()+n,n)+np.arange(n.sum())

def subset(b,index,length):
    return NS(d=NS(name=b.d.name,rows=b.d.rows[index]),sizes=length,starts=length.cumsum()-length)

def changes(b,a,model,t):
    if model is None or not len(t.src):
        return {k:np.zeros(len(a)) for k in NAMES}
    q,back=np.unique(t.g,return_inverse=True)
    ix=rows_of(b,q)
    local=subset(b,ix,b.sizes[q])
    x=a[ix].copy()
    x[:,8]=1 # activate all of these slates before choosing the V171 control anchors
    fake=controls(local,x)
    broad=np.bincount(fake.row,weights=individual(model,fake),minlength=len(ix))
    broad/=np.maximum(1,np.bincount(fake.row,minlength=len(ix)))
    # Each appended source is the sole anchor in its synthetic slate. The other
    # rows are exactly the real, full slate, in original lexical item order.
    n=b.sizes[t.g]
    row=rows_of(b,t.g)
    ends=(n+1).cumsum()-1
    aug=np.empty(len(row)+len(n),int)
    aug[ends]=t.src
    candidates=np.ones(len(aug),bool);candidates[ends]=False
    aug[candidates]=row
    x=a[aug].copy();x[:,8]=0;x[ends,8]=1
    d=pairs(subset(b,aug,n+1),x)
    np.testing.assert_array_equal(aug[d.source],np.repeat(t.src,n))
    np.testing.assert_array_equal(aug[d.row],row)
    np.testing.assert_array_equal(ix[rows_of(local,back)],row)
    effect=individual(model,d)-broad[rows_of(local,back)]
    has_word=np.logical_or.reduceat(t.word,n.cumsum()-n)
    age=a[t.src,10].astype(float)+t.lag/3600.
    assert np.all(age>0)
    weight=np.repeat(np.exp(-age/96.)*(1+.35*(a[t.src,8]>1)),n)
    def aggregate(ok):
        w=weight*ok
        val=np.bincount(row,weights=w*effect,minlength=len(a))
        mass=np.bincount(row,weights=w,minlength=len(a))
        result=.09*np.clip(val/np.maximum(.5,mass),-1.25,1.25)
        assert not result[a[:,8]>0].any() and np.isfinite(result).all()
        return result
    return dict(absent=aggregate(t.valid&np.repeat(has_word,n)),exact=aggregate(t.word),context=aggregate(t.valid))

class Visit:
    def __init__(self): self.history=[]
    def __call__(self,b,a,z):
        day=int(b.d.name)
        assert len(self.history)==min(day,3)
        base=current(b,a,z)[0]
        t=collect(b,a)
        model=fit(self.history,False) if day else None
        if model is not None:assert sum(p.numel() for p in model.pair.parameters())==128
        delta=changes(b,a,model,t)
        stats=dict(fit_days=list(range(len(self.history))),links=t.links,sources=len(t.src),groups=len(np.unique(t.g)),
                   pairs=int(t.valid.sum()),shared=int(t.word.sum()))
        if day<3:self.history.append(examples(pairs(b,a)))
        p=heads(b)
        original=edge(b,a,base,base,p)['veto']
        scores={}
        for k,v in delta.items():
            active=np.logical_or.reduceat(v!=0,b.starts)
            r=edge(b,a,base,base+v,p)['veto']
            changed=np.logical_or.reduceat((r!=original)&((r>-10)|(original>-10)),b.starts)
            assert not np.any(changed&~active)
            stats[k]=dict(rows=int((v!=0).sum()),slates=int(active.sum()),top10=int(changed.sum()))
            scores[k]=r
        write(OUT/f'coverage_{day}.json',stats)
        print(day,stats,flush=True)
        return scores

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    trial('v181/absent.py',SPEC,OUT,Visit(),NAMES)
    against(OUT,NAMES)
