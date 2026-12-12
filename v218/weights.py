"""Bounded entropy calibration on all displayed slates, with no labels in the fit."""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from v218.panel import REFS

def attributes(f,library=False,edits=False):
    age=lambda x:np.where(np.isfinite(x),np.searchsorted([24.,48.,72.,96.],x,side='right'),5)
    bins=lambda k,edges:np.searchsorted(edges,f[k])
    features=dict(category=f.category,known=f.known,history=f.history,mixed=f.mixed,
                 category_age=age(f.category_age),item_age=age(f.item_age),category_known=f.category_known,
                 views=bins('views',[0.,5.,30.,100.,300.,1000.]),price_known=bins('has_price',[.8,.99]),
                 budget=bins('budget',[0.,.5,.99]),size=bins('size',[9,15,30,50,80]),
                 pctr=bins('mean_pctr',[.01,.03,.05,.1,.2]),top_pctr=bins('best_pctr',[.05,.10,.2,.4]),
                 daily_repeat=bins('return_rate',[0.,.25,.5,.75,.99]),leader_repeat=f.leader_repeat,
                 phrase=bins('phrase_count',[1,2,5,20,50]),fresh=bins('fresh',[0.,.05,.2,.5]))
    if library:
        features.update(seen_phrase=f.seen_phrase,seen_leader=f.seen_leader,
                        seen_share=bins('seen_share',[0.,.25,.5,.75,.99]))
    if edits:
        for k in REFS:
            features[k+'_risk']=bins(k+'_risk',[0.,.015,.035,.15,.35])
            features[k+'_first']=f[k+'_first']
            features[k+'_set']=f[k+'_set']
            features[k+'_positions']=bins(k+'_positions',[0.,2.,4.,7.])
    return pd.DataFrame(features)

class Balance:
    def __init__(self,source,test,library,edits,repeat="matched"):
        k=attributes(source,library,edits)
        dest=attributes(test,library,edits)
        assert repeat in ("matched","raw","none")
        if repeat!="raw":
            drop=["leader_repeat","daily_repeat","phrase"]
            k=k.drop(columns=drop);dest=dest.drop(columns=drop)
        n=len(k)
        both=pd.concat([k,dest],ignore_index=True)
        cols=[];keys=[];sparse_test=0.
        for key in k:
            for v in pd.unique(both[key]):
                x=(both[key].to_numpy()==v)
                if x[:n].sum()<100:
                    sparse_test+=x[n:].mean()
                    continue
                if (~x[:n]).sum()<100:continue
                cols.append(x);keys.append(key)
        if repeat=="matched":
            for key in ["visible_leader","visible_share","visible_phrase"]:
                cols.append(np.r_[source[key].to_numpy(),test[key].to_numpy()])
                keys.append(key)
        self.sparse_test=sparse_test
        X=sparse.csr_matrix(np.stack(cols,axis=1),dtype=float)
        self.X=X[:n]
        self.destination=X[n:]
        self.keys=np.array(keys)
        self.mean=np.asarray(self.X.mean(0)).ravel()
        self.sd=np.maximum(np.sqrt(np.maximum(np.asarray(self.X.power(2).mean(0)).ravel()-self.mean**2,0)),.10)
        self.target=np.asarray(X[n:].mean(0)).ravel()
        self.n=n
    def solve(self,cap,penalty=.005):
        n=self.n;X=self.X
        lo=1./cap
        offset=-np.log(cap)
        shift=(self.target-self.mean)/self.sd
        def value(theta,out=False):
            r=theta[1:]/self.sd
            z=theta[0]+X@r-self.mean@r
            link=z+offset
            w=lo+(cap-lo)*expit(link)
            if out:return w
            loss=lo*z.mean()+(cap-lo)*np.logaddexp(0.,link).mean()-theta[0]-theta[1:]@shift+.5*penalty*(theta[1:]@theta[1:])
            grad=(np.asarray(X.T@w).ravel()/n-self.mean*w.mean())/self.sd-shift+penalty*theta[1:]
            return loss,np.r_[w.mean()-1.,grad]
        res=minimize(value,np.zeros(len(self.mean)+1),method='L-BFGS-B',jac=True,
                     options=dict(maxiter=1200,ftol=1.e-13,gtol=1.e-8,maxcor=30))
        assert res.success and np.max(np.abs(res.jac))<5.e-6,res.message
        w=value(res.x,True)
        assert np.isfinite(w).all() and w.min()>=lo and w.max()<=cap
        pre=(self.mean-self.target)/self.sd
        post=(np.asarray(X.T@w).ravel()/w.sum()-self.target)/self.sd
        info=dict(features=len(self.mean),sparse_target_mass_sum=self.sparse_test,
                  max_abs_smd_before=np.max(abs(pre)),max_abs_smd_after=np.max(abs(post)),
                  rms_smd_before=np.sqrt(np.mean(pre**2)),rms_smd_after=np.sqrt(np.mean(post**2)),
                  max_residual_feature=self.keys[np.argmax(abs(post))],
                  min_weight=w.min(),max_weight=w.max(),p95_weight=np.quantile(w,.95),
                  average_weight=w.mean(),display_ess=w.sum()**2/(w@w),n_displays=n)
        return w,info
