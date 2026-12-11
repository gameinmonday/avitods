"""A separate conditional choice model on the higher test-odds domain."""
import numpy as np
import pandas as pd
from v28.common import ROOT,write,frame,BASE,restore,reference,compare28,Boundary,digest
from v23.contrast import fit,pairs
from v24.transport import row_weights
OUT=ROOT/'results_v28/local'
SPEC={'primary':'specialist','compare':'agreed','training':BASE['schedule'],
      'region':'Use only V11 domain odds >=1 for updating V25 branch. V24 branch stays fixed. Train local pair logit on true higher-odds region only.',
      'denoising':'Same V23 regularization for small sample. Keep 20% of the change in normalized scores clipped to 0.12. Control suppresses dimensions if their sign disagrees on full and specialist fits.',
      'rule':'Positive both D3 and D4 vs V27, D3 at least three of five parts, V11 primary positive late and pooled.'}
def main():
    write(OUT/'choice.json',{**SPEC,'sha256':digest(ROOT/'v28/local.py')})
    ref=reference()
    records=[]; pool=[]; allhist=[]
    for day in range(5):
        b=Boundary(day,labels=True)
        v,_,_,ratio,x,names=restore(b)
        history=BASE['schedule'][str(day)]
        ans=dict(specialist=v,agreed=v)
        if history:
            spec=fit([pool[j] for j in history])
            general=fit([allhist[j] for j in history])
            agree=spec*(spec*general>0)
            write(OUT/f'coef{day}.json',dict(names=['gap',*names],spec=spec.tolist(),general=general.tolist()))
            for k,beta in zip(ans,[spec,agree]):
                raw=.20*(x@beta[1:])/max(.5,beta[0])
                ans[k]=v+np.where(ratio>=1,np.clip(raw,-.12,.12),0.)
        if day<3:
            z,t,w=pairs(b,v,x)
            reg=row_weights(b,v,ref)>=1
            allhist.append((z,t,w))
            pool.append((z[reg],t[reg],w[reg]))
        f=frame(b,dict(v27=v,**ans),ref)
        print(day,[round((f[k]-f.v27).mean()*1e6) for k in ans],flush=True)
        records.append(f)
        del b,x
    compare28(pd.concat(records,ignore_index=True),list(ans),OUT)
if __name__=='__main__':main()
