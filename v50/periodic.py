"""Test periodic matching of listings published much farther apart than the existing bulk correction."""
from v42.returning import np,ROOT,experiment
from v45.catalog import variants as catalog
from v46.protect import against45
OUT=ROOT/'results_v50/periodic'
SPEC={'primary':'periodic','clock':'Take the pairwise age difference using the same current slate. A shared offset cancels. For ages one or more days apart, consider near-integer numbers of days or hours. Adjust coincidence tolerance by the numeric resolution of both ages. Require either multiple corroborations or strong price similarity.',
      'diagnostics':'Only near-day matches, and no requirement on price.',
      'gate':'All, weighted late, D0-2 positive, both D3 and D4 positive and D3 3+ parts vs V45.'}
def graph(b,a):
    result=np.zeros((len(a),3))
    ages=a[:,2].astype(float)*86400
    resolution=np.spacing(a[:,2])*86400.
    logprice=np.log1p(a[:,1])
    for size in np.unique(b.sizes):
        if size<5:continue
        rows=b.starts[b.sizes==size]
        for idx in range(0,len(rows),400):
            ii=rows[idx:idx+400,None]+np.arange(size)
            def pairs(x):return abs(x[ii][:,:,None]-x[ii][:,None,:])
            seconds=pairs(ages)
            tol=1.25+.5*(resolution[ii][:,:,None]+resolution[ii][:,None,:])
            eqday=abs(seconds-86400*np.rint(seconds/86400))
            eqhour=abs(seconds-3600*np.rint(seconds/3600))
            day=(seconds>80000)*np.exp(-eqday/(tol+10))
            hour=(seconds>3500)*np.exp(-eqhour/tol)
            match=np.maximum(day,hour*.55/(1+tol/5))
            price=np.exp(-pairs(logprice)/.16)
            tied=pairs(logprice)<1e-7
            total=np.sum(match,axis=2)
            cert=np.sum(match*(.60*price+.4*tied),axis=2)
            result[ii,0]=np.minimum(1.5,cert+.45*np.maximum(total-.8,0))
            result[ii,1]=np.minimum(1.5,np.sum(day,axis=2))
            result[ii,2]=np.minimum(1.5,total)
    result[result<.1]=0.
    return -.105*result*np.where(a[:,8,None]>0,.35,1.)
def variants(b,a,base):
    prior=catalog(b,a,base)['catalog']
    return {k:prior+w for k,w in zip(['periodic','daily','all_times'],graph(b,a).T)}
if __name__=='__main__':
    experiment('v50/periodic.py',SPEC,variants,OUT)
    against45(OUT,['periodic','daily','all_times'])
