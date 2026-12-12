"""Test the explicit contact factorization standalone and on V109's cutoff decisions."""
from v112.train import ROOT,OUT,write,np,SPEC
from v112.model import scores
from v109.verify import OUT as V109,forecasts,heads,swap
from v105.history import anchor,run,pd,details
from v111.contacts import against
from v19.bench import frame,reference,Boundary
from evaluate import PreparedNDCG
IND=ROOT/'results_v112/individual'
NAMES=['utility','protect','mixed']
def read(b):
    d=b.d
    def load(n):return np.load(OUT/(n+'.npy'),mmap_mode='r')
    if d.name=='0':
        x=np.empty((len(d.rows),4),np.float32)
        for i in (0,1):
            j=np.flatnonzero(d.fold==i)
            np.testing.assert_array_equal(d.rows[j],np.load(ROOT/f'results_all_days/work/day0_fold{i}/split/test_rows.npy'))
            x[j]=load(f'half{i}')
    elif d.name in ('3','4'):
        rows=np.flatnonzero(np.load(ROOT/'cache/day_train.npy',mmap_mode='r')>=3)
        idx=np.searchsorted(rows,d.rows)
        np.testing.assert_array_equal(d.rows,rows[idx])
        x=load('late')[idx]
    else:x=load('test' if d.name=='test' else 'day'+d.name)
    assert x.shape==(len(d.rows),4) and np.isfinite(x).all() and np.all((x>0)&(x<=1))
    return scores(x)
def actions(b,versions):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    n=np.minimum(b.sizes[ok],10)
    jj=np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n)
    loc=np.repeat(b.starts[ok],n)+jj
    w=m.discount[jj]/np.repeat(m.ideal[ok],n)
    rows=[]
    for k,x in versions.items():
        ids=np.lexsort((b.d.item,-x,b.d.group))[loc];y=b.d.y[ids]
        c=3*w[y==3].sum();a=w[y==1].sum()
        np.testing.assert_allclose((a+c)/len(n),m.mean(x),rtol=0,atol=2e-15)
        rows.append(dict(day=int(b.d.name),name=k,n=len(n),weighted_contacts=c,weighted_opens=a,
                         contact_slots=int((y==3).sum()),open_slots=int((y==1).sum())))
    return rows
def standalone():
    ref=reference();frames=[];parts=[]
    keys=['tiny112','expected','contact_gain','mean_pair']
    for day in range(5):
        b=Boundary(day,labels=True)
        f=read(b);prior=forecasts(b,V109).astype(float).prod(1)
        versions=dict(tiny112=f['utility'],expected=f['expected'],contact_gain=f['contact_gain'],mean_pair=.5*(f['utility']+prior),tiny109=prior)
        x=frame(b,versions,ref)
        print(day, x.tiny112.mean(),x.tiny109.mean(),flush=True)
        frames.append(x);parts.extend(actions(b,versions))
    df=pd.concat(frames,ignore_index=True)
    IND.mkdir(exist_ok=True,parents=True)
    df.to_csv(IND/'per_query.csv.gz',index=False,float_format='%.17g')
    pd.DataFrame(parts).to_csv(IND/'actions.csv',index=False)
    rows=[]
    for k in keys:
        write(IND/f'{k}.json',details(df.rename(columns={k:'candidate'})))
        s=details(df.drop(columns='v15').rename(columns={k:'candidate','tiny109':'v15'}))
        for label,value in [*s['days'].items(),*[(k,s[k]) for k in ('early','all','late','contacts')]]:
            change=value['vs_v15']
            rows.append(dict(model=k,part=label,ndcg=value['candidate'],v109=value['v15'],delta=change['mean'],
                         low=change['ci95'][0],high=change['ci95'][1],weighted_delta=value['weighted_vs_v15']['mean']))
    tab=pd.DataFrame(rows);tab.to_csv(IND/'matched.csv',index=False)
    print(tab[tab.part.isin(['all','late','contacts'])].to_string(index=False))
class Veto:
    def __init__(self):self.parts=[]
    def __call__(self,b,a,base,v):
        z,w,w102=anchor(b,a,base,v)
        ref=swap(b,b.v12,[heads(b).mean(0)],1)
        delta=b.v12-ref
        old=forecasts(b,V109).astype(float).prod(1)
        f=read(b)
        prefer=lambda x:np.add.reduceat(x*(-np.sign(delta)),b.starts)>0
        transform=lambda order:w102+np.repeat(~order,b.sizes)*delta
        out=dict(v109=transform(prefer(old)),utility=transform(prefer(f['utility'])),
                 protect=transform(prefer(old)|prefer(f['contact_gain'])),mixed=transform(prefer(old+f['utility'])))
        self.parts.extend(actions(b,out))
        return dict(v67=z,v81=w,v102=w102,**out)
def verify():
    fn=Veto()
    run('v112/verify.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    tab=pd.DataFrame(fn.parts)
    tab.to_csv(OUT/'actions.csv',index=False)
    print(tab.drop(columns='day').groupby('name').sum().to_string())
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser();cli.add_argument('mode',choices=['standalone','veto'])
    if cli.parse_args().mode=='standalone':standalone()
    else:verify()
