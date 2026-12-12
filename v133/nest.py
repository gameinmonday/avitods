"""Adjust the probability mass of a near-duplicate family within a single search."""
import ctypes,subprocess,tempfile
from pathlib import Path
from v114.ablate import decompose,ROOT,run,np,against,pd,write
from v112.verify import actions
from v31.intent import OUT as WORDS
from v19.bench import digest
OUT=ROOT/'results_v133/nest'
NAMES=['competing','exact','symmetric']
CPP=ROOT/'v133/similarity.cpp'
SPEC=dict(primary='competing',anchor='V109 veto',source=digest(CPP),
   hypothesis='A set of equivalent offers may split choice probability. Discount each for the presence of close substitutes, with larger effect for the less competitive offer. No title, listing or action from another slate.',
   rule='Compare positive prices at log distance <=0.55. For an exact title use Jaccard one. Otherwise require at least two shared V31 modifiers and Jaccard >=.5. Similarity is Jaccard squared times exp(-price distance/.24). Sum similarities weighted by probability of preferring the other row under the V109 softmax at inverse temperature .65. Subtract .12*log1p(mass), capped at .25, 70% smaller for previously viewed rows. Controls: exact titles only, or share symmetric .5.',
   gate='Early, D3 (>=3 parts), D4, late, all and reweighted late and all positive vs V109. Then stress and temporal gap. Dates reused.')
def compile_kernel():
    with tempfile.TemporaryDirectory() as work:
        dst=Path(work)/'kernel.so'
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(CPP),'-o',str(dst)],check=True)
        fn=ctypes.CDLL(str(dst)).mass
    fn.argtypes=[ctypes.c_int64]+[ctypes.c_void_p]*6
    fn.restype=None
    return fn
def mass(fn,starts,mods,title,price,score):
    d=np.zeros((len(price),3),np.float64)
    x=[np.ascontiguousarray(np.r_[starts,len(price)],np.int64),np.ascontiguousarray(mods,np.int32),np.ascontiguousarray(title,np.int32),
       np.ascontiguousarray(np.log1p(price.astype(float))),np.ascontiguousarray(score,np.float64),d]
    assert x[1].shape==(len(price),12) and x[2].shape==x[4].shape==(len(price),) and x[0][0]==0 and min(np.diff(x[0]))>0
    fn(len(starts),*[a.ctypes.data for a in x])
    assert np.isfinite(d).all() and np.all((d>=0)) and np.all(d[:,0]>=d[:,1])
    np.testing.assert_allclose(np.add.reduceat(d[:,0]-d[:,2],starts),0,atol=1e-10)
    return d
def changes(b,a,z,fn):
    part='train' if b.d.name!='test' else 'test'
    mods=np.load(WORDS/f'{part}_modifiers.npy',mmap_mode='r')[b.d.rows]
    title=np.load(ROOT/f'nn_cache/{part}_title.npy',mmap_mode='r')[b.d.rows]
    d=mass(fn,b.starts,mods,title,a[:,1],z)
    return {k:-np.minimum(.25,.12*np.log1p(x))*np.where(a[:,8]>0,.3,1.) for k,x in zip(NAMES,d.T)}
class Trial:
    def __init__(self):self.log=[];self.fn=compile_kernel()
    def __call__(self,b,a,base,v):
        anchors,_=decompose(b,a,base,v)
        z=anchors['v109'];d=changes(b,a,z,self.fn)
        write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int((x!=0).sum()),queries=int(np.logical_or.reduceat(x!=0,b.starts).sum())) for k,x in d.items()})
        scores={k:z+x for k,x in d.items()}
        self.log.extend(actions(b,dict(v109=z,**scores)))
        return anchors|scores
if __name__=='__main__':
    fn=Trial()
    run('v133/nest.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    pd.DataFrame(fn.log).to_csv(OUT/'actions.csv',index=False)
