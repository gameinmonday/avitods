"""Expected changes of linear NDCG under independent Gaussian noise in the base scores."""
from numpy.polynomial.hermite import hermgauss
from scipy.special import ndtr
from v174.factorial import one,GAP,block,pairs,examples,torch,dataset,ROOT,PreparedNDCG,current,digest,np,pd,write
OUT=ROOT/'results_v175/jitter'
SCALES=[0.,.03,.10,.25]
def distances(b,mask,base):
    # Positive items are associated with all rivals, including unclicked ones.
    g=np.repeat(np.arange(len(b.starts)),b.sizes)
    own=np.flatnonzero((b.d.y>0)&mask[g])
    n=b.sizes[g[own]]
    loc=np.arange(n.max())
    rows=b.starts[g[own],None]+loc
    ok=(loc<n[:,None])&(own[:,None]!=rows)
    rows[~ok]=own[:,None].repeat(len(loc),axis=1)[~ok]
    first=b.d.item[rows]<b.d.item[own,None]
    ideal=PreparedNDCG(b.d.group,b.d.item,b.d.y).ideal
    weights=b.d.y[own]/ideal[g[own]]
    return own,rows,ok,first,weights,g[own],len(b.starts)
def gains(data,s,scale,nodes=28):
    own,rows,ok,first,weights,group,n=data
    difference=s[rows]-s[own,None]
    discount=1./np.log2(2.+np.arange(10))
    if scale==0:
        before=((difference>0)|((difference==0)&first))&ok
        return np.bincount(group,weights=weights*np.r_[discount,0][np.minimum(10,before.sum(1))],minlength=n)
    x,w=hermgauss(nodes)
    x*=np.sqrt(2.)
    w/=np.sqrt(np.pi)
    # Condition on the positive candidate's own additive noise. Remaining comparisons are independent.
    p=np.zeros((10,len(own),nodes))
    p[0]=1.
    for j in range(rows.shape[1]):
        chance=ndtr(difference[:,j,None]/scale-x)*ok[:,j,None]
        # Truncate the Poisson-binomial recurrence because contributions after item 10 are zero.
        temp=p*chance
        p-=temp
        p[1:]+=temp[:-1]
    assert (p>=-1e-15).all() and (p.sum(0)<=1+1.e-12).all()
    return np.bincount(group,weights=weights*((discount@(p@w))),minlength=n)
def check():
    fake=(np.array([0]),np.array([[1]]),np.ones((1,1),bool),np.zeros((1,1),bool),np.array([1.]),np.array([0]),1)
    for gap in [-.5,-.1,0.,.1,.5]:
        p=ndtr(gap/(.1*np.sqrt(2.)))
        np.testing.assert_allclose(gains(fake,np.array([gap,0.]),.1),p+(1-p)/np.log2(3),atol=1e-10,rtol=0)
def run():
    check()
    torch.set_num_threads(1)
    rows=[];history=[];err=[]
    for day in range(5):
        b,a,z=dataset(day)
        if day>0:
            m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
            live=(m.ideal>0)&np.logical_or.reduceat(a[:,8]>0,b.starts)
            base=current(b,a,z)[0]
            state=distances(b,live,base)
            n=int((m.ideal>0).sum())
            candidates=[('ordinary',base,one(b,a,history))]
            if day==4:
                candidates.append(('gap',np.load(GAP/'.scratch/base_full.npy'),one(b,a,history[:1])))
            for regime,prior,terms in candidates:
                for sigma in SCALES:
                    ref=gains(state,prior,sigma)
                    if sigma>0 and day==4:ref2=gains(state,prior,sigma,56)
                    for key,delta in terms.items():
                        value=gains(state,prior+delta,sigma)-ref
                        if sigma==0:
                            exact=m.per_query(prior+delta)-m.per_query(prior)
                            np.testing.assert_allclose(value[live],exact[live],rtol=0,atol=1.e-15)
                        if sigma>0 and day==4:
                            second=gains(state,prior+delta,sigma,56)-ref2
                            err.append(abs((value-second).sum()/n))
                        rows.append(dict(day=day,regime=regime,model=key,sigma=sigma,n=n,active=int(live.sum()),delta=value.sum()/n))
                print(day,regime,'finished',flush=True)
        if day<3:history.append(examples(pairs(b,a)))
    OUT.mkdir(exist_ok=True,parents=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'days.csv',index=False)
    day0=int((np.maximum.reduceat(np.load(ROOT/'cache/y_train.npy')[np.load(ROOT/'cache/day_train.npy')==0],
        block(0)[0].starts)>0).sum())
    totals=[]
    for period,mask in [('all',frame.regime=='ordinary'),('late',(frame.regime=='ordinary')&(frame.day>=3)),('gap',frame.regime=='gap')]:
        for (model,sigma),v in frame[mask].groupby(['model','sigma']):
            n=v.n.sum()+(day0 if period=='all' else 0)
            totals.append(dict(period=period,model=model,sigma=sigma,n=n,delta=(v.n*v.delta).sum()/n))
    t=pd.DataFrame(totals);t.to_csv(OUT/'overall.csv',index=False)
    write(OUT/'design.json',dict(sha256=digest(ROOT/'v175/jitter.py'),scales=SCALES,nodes=28,day4_max_abs_change_with_56_nodes=max(err),
        design='Hold prior-view offsets fixed and add iid Gaussian noise to each baseline row. Expected NDCG change conditional on each historical slate, integrated analytically over rivals and by Gauss-Hermite quadrature over own score. Arbitrary score units for sensitivity, not a confidence interval or leaderboard estimate. Day 0 unchanged.'))
    print(t.pivot(index=['period','model'],columns='sigma',values='delta').mul(1e6).round(2))
if __name__=='__main__':run()
