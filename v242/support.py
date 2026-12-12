"""Audit integer ranks and describe agreement of half-archives in V240 changed blocks."""
from v242.early import ROOT,full,read,compact,signed
from v241.blocks import proposals
from v240.rules import changes
from v233.base import np,pd,dataset,read as prior,PreparedNDCG
OUT=ROOT/'results_v242/support'

def integers():
    # Exhaustive half-tie numerators for up to 24 neighbors.
    triples=np.asarray([(n,i,j) for n in range(25) for i in range(2*n+1) for j in range(2*n+1)],
                       dtype=np.uint8)
    x=np.zeros((len(triples),20),np.float16)
    x[:,0]=triples[:,0]
    for i,k in enumerate([10,16],start=1):x[:,k]=triples[:,i]/np.maximum(1,2*triples[:,0])
    np.testing.assert_array_equal(compact(x),triples)
    a=np.zeros((len(x),9));a[:,1]=1.
    np.testing.assert_array_equal(changes(a,x)['demand'],.10*signed(triples))
    return len(triples)

def part(key):
    # Clustered intervals are reported by the main comparison. All tables
    # here are descriptive decompositions of the locked V240 ranking.
    b,a,_=dataset(4 if key=='gap' else int(key))
    s=prior(key)
    x=full(key)
    f=signed(compact(x))
    v=signed(read(key))
    active=(a[:,1]>0)&(a[:,8]==0)
    eligible=active&(f!=0)
    agree=(v==f[:,None]).sum(1)
    oppose=(v==-f[:,None]).any(1)
    rule=changes(a,x)['demand']
    np.testing.assert_array_equal(rule,.10*active*f)
    plan=proposals(b,s,rule)
    # A proposed block gets the confidence of the least-supported moved
    # listing with a nonzero proposed score shift.
    ix=plan.ix
    support=np.minimum.reduceat(np.where(eligible[ix],agree[ix],5),plan.begin)
    opposite=np.logical_or.reduceat(eligible[ix]&oppose[ix],plan.begin)
    assert (support<5).all()
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    y=b.d.y[ix]
    n=(m.ideal>0).sum()
    delta=y*plan.weights/np.maximum(m.ideal[plan.groups[plan.labels]],1.)
    total=np.add.reduceat(delta,plan.begin)
    contact=np.add.reduceat(delta*(y==3),plan.begin)
    np.testing.assert_allclose(total.sum()/n,m.mean(plan.proposal)-m.mean(s),atol=2.e-15)
    rows=[]
    for mode,categories,values in [('agree',range(5),support),('opposite',[0,1],opposite)]:
        for c in categories:
            where=values==c
            rows.append(dict(period=key,mode=mode,bucket=c,n=n,blocks=where.sum(),
                  mass=total[where].sum(),contacts=contact[where].sum(),wins=(total[where]>1.e-14).sum(),
                  losses=(total[where]< -1.e-14).sum()))
    direction=[]
    for d in [1,-1]:
        t=eligible&(f==d)
        direction.append(dict(period=key,direction=d,active=t.sum(),matched=(agree[t]/4).mean(),
                    conflict=oppose[t].mean(),neither=(agree[t]==0).mean(),unanimous=(agree[t]==4).mean()))
    return rows,direction

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    print('integer rank combinations checked',integers(),flush=True)
    records=[];rows=[]
    for key in ['0','1','2','3','4','gap']:
        b,d=part(key)
        records.extend(b);rows.extend(d)
    f=pd.DataFrame(records)
    f.to_csv(OUT/'blocks.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'frequency.csv',index=False)
    for name in ['all','late','gap']:
        take=dict(all=['0','1','2','3','4'],late=['3','4'],gap=['gap'])[name]
        g=f[f.period.isin(take)].groupby(['mode','bucket']).sum(numeric_only=True)
        g['gain']=1.e6*g.mass/g.n
        g['contact']=1.e6*g.contacts/g.n
        g['block_mean']=1.e6*g.mass/g.blocks
        print(name,g[['blocks','wins','losses','gain','contact','block_mean']].round(2).to_string(),flush=True)
