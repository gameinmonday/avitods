"""Local impression inputs for the conserving duel ranker. Fitted scaling uses earlier days only."""
from v203.data import Blocks,raw,np,ROOT
from v186.context import digest,write
from pathlib import Path
import torch
class Records(Blocks):
    def __init__(self,part):
        super().__init__(part)
        self.raw=raw('X',part)
        self.hist=raw('history_context',part,'v2/cache')
        self.ctx=raw('context',part)
    def all(self,i):
        return np.nan_to_num(np.concatenate([self.x[i].astype(np.float32)/32,self.ctx[i],self.hist[i]],axis=-1),nan=0.,posinf=4.,neginf=-4.).clip(-8.,8.)
    def norm(self,h):
        i=np.flatnonzero(np.repeat(self.day<h,self.sizes))[::13]
        t=self.all(i)
        self.avg=t.mean(0,dtype=np.float64).astype(np.float32)
        self.std=np.maximum(.05,t.std(0,dtype=np.float64)).astype(np.float32)
    def prepare(self,g,mode):
        size=self.sizes[g]
        a=np.arange(size.max())
        ok=a[None,:]<size[:,None]
        rows=self.starts[g,None]+a*ok
        x=((self.all(rows)-self.avg)/self.std).clip(-4.,4.)
        base=self.raw[rows,0]
        base=np.nan_to_num(np.clip(base,.001,.99),nan=.01)
        info=dict(x=torch.from_numpy(x),ok=torch.from_numpy(ok),cat=torch.from_numpy(self.cat[g]),
                  logit=torch.from_numpy(np.log(base/(1.-base))+2.25),relations=None)
        if mode!='local':
            # All relation inputs are symmetric. A price match at zero is not counted.
            def difference(t):return np.abs(t[:,:,None]-t[:,None,:])
            def both(t):return t[:,:,None]&t[:,None,:]
            p=self.raw[rows,1]
            seen=self.raw[rows,8]>0
            elapsed=self.raw[rows,12]
            budget=self.raw[rows,13]
            same=(difference(elapsed)==0)&(difference(budget)==0)&both(budget>0)
            age=self.raw[rows,2]
            # Tiny signed bag of content words computed by two integer hashes.
            token=self.title[rows,:9,0]
            bucket=(token%64)
            sign=(1.-2.*((token//64)%2))*(token!=0)
            title=np.zeros(rows.shape+(64,),np.float32)
            ix=np.arange(rows.size)[:,None]
            np.add.at(title.reshape(-1,64),(ix,bucket.reshape(rows.size,-1)),sign.reshape(rows.size,-1))
            title/=np.linalg.norm(title,axis=2,keepdims=True).clip(min=.1)
            t=title@title.transpose(0,2,1)
            rel=np.stack([t,np.exp(-difference(np.log1p(p))*3.),np.exp(-difference(age)/.75),
                np.exp(-difference(np.log(base))*2.),same,(difference(p)==0)&both(p>0),seen[:,:,None]|seen[:,None,:]],axis=-1)
            info['relations']=torch.from_numpy(np.nan_to_num(rel,nan=0.).astype('float32'))
        return info,rows
