"""Non-fitted impression features for a slate encoder. All context is local to one display."""
from pathlib import Path
import numpy as np
from v190.tokens import ROOT,TEMP,build,sha
from evaluate import group_starts
import json
FOLDER=ROOT/'results_v203/data'
def raw(name,part,where='cache'):
    return np.load(ROOT/f'{where}/{name}_{part}.npy',mmap_mode='r')
def fields(part):
    a=raw('X',part);t=raw('text',part)
    shape=raw('offer_shape',part,'v2/cache')
    return a,t,shape
def prepare(part):
    build(part)
    FOLDER.mkdir(parents=True,exist_ok=True)
    file=TEMP/f'local_{part}.npy'
    f=FOLDER/f'{part}.json'
    if f.exists() and file.exists():
        r=json.loads(f.read_text())
        if r['source']==sha(__file__) and sha(file)==r['sha']:return
    a,t,s=fields(part)
    def get(x,txt,shape):
        log=np.log1p
        p=x[:,0].clip(.0001,.99)
        num=np.stack([np.log(p/(1-p))+2.25,(log(x[:,1])-8)/2.3,(log(x[:,2])-4.)/2.5,
            1*(x[:,1]==0),x[:,5],x[:,6],log(x[:,7])*.3,log(x[:,8]),log(x[:,9])*.4,
            (log(x[:,10])-3)*.65,x[:,11],(log(x[:,12])-3)*.65,(log(x[:,13])-8)/2.2,x[:,14]*.6,
            np.abs(x[:,14])*.6,np.isnan(x[:,14]),log(x[:,15])*.7-2.,x[:,16]*3-1.5,x[:,17],
            x[:,18]*10,x[:,19]*6-1.,x[:,20]*15.,x[:,21]*8,x[:,22],x[:,23]*3-1.5,
            x[:,24],(log(x[:,26])-8)/2.3,x[:,28]*3-1.5,x[:,29],(log(x[:,31])-4.)/2.5,
            x[:,33]*3-1.5,x[:,34]*3-1.5,x[:,35],x[:,36],x[:,37],log(x[:,38]),x[:,39],x[:,40],
            x[:,41]*2,x[:,42],x[:,45],x[:,46]*4,x[:,47],x[:,48]*4,x[:,49]*2,
            np.log(p/(.001+x[:,19])),np.exp(-x[:,2]/7),np.exp(-x[:,2]/45),np.exp(-x[:,10]/24),
            np.exp(-x[:,12]/24),(x[:,8]>=2),x[:,14]<-.1,x[:,14]>.1,np.exp(-np.abs(x[:,14])),
            txt[:,0]/18.,txt[:,1]/30.,txt[:,2]*.4,txt[:,3]*.2,
            shape[:,0]/8,shape[:,1]/3,shape[:,2],shape[:,3]/8,shape[:,4]/3,shape[:,5],shape[:,6],
            shape[:,7],shape[:,10],shape[:,11],shape[:,12],shape[:,13]],axis=1).astype('float32')
        # Exclude vocabulary / corpus-weighted text columns 11 and 12.
        lexical=txt[:,[4,5,6,7,8,9,10,*range(13,32)]].copy()
        lexical[:,9]/=6.;lexical[:,10]/=4.
        u=np.concatenate([num,lexical],axis=1)
        return np.rint(np.nan_to_num(u,nan=0.).clip(-3.9,3.9)*32).astype('int8')
    width=get(a[:1],t[:1],s[:1]).shape[1]
    tmp=file.with_suffix('.partial')
    dest=np.lib.format.open_memmap(tmp,mode='w+',dtype='int8',shape=(len(a),width))
    for k in range(0,len(a),80000):
        sl=slice(k,k+80000)
        dest[sl]=get(a[sl],t[sl],s[sl])
    dest.flush();del dest
    tmp.replace(file)
    meta=dict(source=sha(__file__),sha=sha(file),n=len(a),width=width)
    f.write_text(json.dumps(meta,indent=2)+'\n')
    print(part,meta,flush=True)
class Blocks:
    def __init__(self,part):
        prepare(part)
        self.group=raw('g',part);self.starts=group_starts(self.group);self.sizes=np.diff(np.r_[self.starts,len(self.group)])
        self.x=np.load(TEMP/f'local_{part}.npy',mmap_mode='r')
        self.title=np.load(TEMP/f'{part}_title.npy',mmap_mode='r')
        self.query=np.load(TEMP/f'{part}_query.npy',mmap_mode='r')
        self.day=raw('day',part)[self.starts]
        a=raw('X',part)
        self.loc=a[:,4].astype('int32')
        self.cat=a[self.starts,3].astype('int32')
        assert self.cat.min()>=0 and self.cat.max()<128
        self.y=raw('y','train') if part=='train' else None
        self.rows=np.arange(len(self.sizes))
        self.positive=None if self.y is None else np.maximum.reduceat(self.y,self.starts)>0
    def batches(self,selected,limit,rng=None):
        stops=[8,16,24,30,35,40,50,66,100]
        assert self.sizes.max()<=stops[-1]
        lower=0
        out=[]
        for hi in stops:
            group=selected[(self.sizes[selected]>lower)&(self.sizes[selected]<=hi)]
            lower=hi
            if len(group):
                if rng is not None:group=rng.permutation(group)
                m=max(1,limit//hi)
                out.extend(group[i:i+m] for i in range(0,len(group),m))
        if rng is not None:rng.shuffle(out)
        return out
    def batch(self,group):
        import torch
        lengths=self.sizes[group]
        idx=np.arange(lengths.max())[None,:]
        ok=idx<lengths[:,None]
        rows=self.starts[group,None]+idx*ok
        def value(x):return torch.from_numpy(x)
        return dict(x=value(self.x[rows]).float()/32,title=value(self.title[rows,:10]),query=value(self.query[group]),
            loc=value(self.loc[rows]),cat=value(self.cat[group]),ok=value(ok)),rows
if __name__=='__main__':Blocks('train')
