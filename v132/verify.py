"""Assess leave-one-out learning on standalone slates and within the cutoff check."""
from v132.train import MODES,SPEC,OUT as FAMILY
from v130.train import OUT as V130,np
from v109.verify import OUT as V109,forecasts,heads,swap,anchor,run
from v120.train import OUT as V120
from v111.contacts import against
from v112.verify import actions,pd
from v79.stress import original
from v27.uncertainty import ci
OUT=FAMILY/'decision'
NAMES=['adaptive','uniform','veto','joint','control']
class Trial:
    def __init__(self):self.log=[]
    def __call__(self,b,a,base,v):
        z,w,w102=anchor(b,a,base,v)
        ref=swap(b,b.v12,[heads(b).mean(0)],1)
        prior=forecasts(b,V109).astype(float).prod(1)
        old=forecasts(b,V120).astype(float).prod(1)
        main,ctrl=[forecasts(b,FAMILY/k).astype(float).prod(1) for k in MODES]
        delta=b.v12-ref
        def prefer(s):return np.add.reduceat(s*(-np.sign(delta)),b.starts)>0
        def adjust(x):return w102+np.repeat(~x,b.sizes)*delta
        out=dict(v109=adjust(prefer(prior)),veto=adjust(prefer(main)),joint=adjust(prefer(main)|prefer(prior)),
                 control=adjust(prefer(ctrl)),tiny109=prior,tiny120=old,adaptive=main,uniform=ctrl,tiny130=forecasts(b,V130/"constant").astype(float).prod(1))
        self.log.extend(actions(b,out))
        return dict(v67=z,v81=w,v102=w102,**out)
def matched():
    f=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(V120/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(f.tiny120,ref.loc[f.query_index,'student'])
    np.testing.assert_array_equal(f.tiny109,ref.loc[f.query_index,'teacher_control'])
    prev=pd.read_csv(V130/'decision/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(f.tiny130,prev.loc[f.query_index,'constant'])
    clusters=original().set_index('query_index')
    f['component']=clusters.loc[f.query_index,'component'].to_numpy()
    parts=[*f.groupby('day'),('all',f),('trained',f[f.day>0]),('late',f[f.day>2]),('contacts',f[f.n_contacts>0])]
    results=[]
    for period,g in parts:
        labels=pd.MultiIndex.from_frame(g[['day','component']])
        for name in NAMES:
            for other in (['tiny109','tiny120','tiny130']+(['uniform'] if name=='adaptive' else []) if name in MODES else ['v109']):
                d=(g[name]-g[other]).to_numpy()
                ck=ci(d,np.ones(len(d)),labels)
                results.append(dict(period=period,model=name,reference=other,n=len(g),value=g[name].mean(),base=g[other].mean(),
                    delta=ck['mean'],low95=ck['ci95'][0],high95=ck['ci95'][1],wins=int((d>1e-14).sum()),losses=int((d< -1e-14).sum())))
    tab=pd.DataFrame(results);tab.to_csv(OUT/'matched.csv',index=False)
    print(tab[tab.period=='trained'].to_string(index=False))
if __name__=='__main__':
    fn=Trial()
    run('v130/verify.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    pd.DataFrame(fn.log).to_csv(OUT/'actions.csv',index=False)
    matched()
