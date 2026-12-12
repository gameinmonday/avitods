"""Recompute the original masked V183 pipeline and capture continuous row scores."""
from pathlib import Path
import numpy as np
from unittest.mock import patch
import os,json,hashlib,sys,argparse
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v200/masks'
CACHE=Path(os.environ.get('AVITO_MASK_CACHE','/dev/shm/avito200'))
VERSION='v183'
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
class Scores:
    def __init__(self,key):
        self.key=key;self.i=0
        self.file=CACHE/f'{key}.npy'
        self.cuts=[0]+[0,24,48,72,96]*12
    def add(self,v,cutoff):
        assert self.cuts[self.i]==cutoff and np.isfinite(v).all()
        if self.i==0:
            self.data=np.lib.format.open_memmap(self.file.with_suffix('.partial'),mode='w+',dtype='float64',shape=(len(self.cuts),len(v)))
        self.data[self.i]=v
        self.i+=1
        if self.i%10==0:print(self.key,self.i,flush=True)
    def finish(self):
        assert self.i==61
        self.data.flush()
        self.file.with_suffix('.partial').replace(self.file)
        rec=dict(name=self.key,order=self.cuts,sha=sha(self.file),source=sha(__file__),rows=self.data.shape[1])
        (OUT/f'{self.key}.json').write_text(json.dumps(rec,indent=2)+'\n')
def regular():
    from v183 import stress as s
    initial=s.Duplicates.__radd__
    recorded={day:Scores('d'+str(day)) for day in [3,4]}
    def observe(self,v67):
        f=self.feed
        w=v67+(f.old[f.index]+f.delta)
        cut=s.CUTS[f.index]
        base=w+f.adjustments['v161']
        proposed=base+f.cache[cut]['specific']
        a=f.a[:,:11].copy()
        a[(a[:,8]>0)&(a[:,10]<cut),8]=0
        rank=s.edge(f.b,a,base,proposed,f.heads)['veto']
        v=s.ordered(f.b,proposed,rank)+f.penalties[cut]['expensive']
        recorded[int(f.day)].add(v,cut)
        return initial(self,v67)
    with patch.object(s,'OUT',CACHE/'stress'),patch.object(s.Duplicates,'__radd__',observe):
        s.main()
    import pandas as pd
    for name in ['summary','actions','pooled_masks','replicates']:
        f=Path(name+'.csv')
        left=pd.read_csv(CACHE/'stress'/f)
        old=pd.read_csv(s.OUT/f)
        pd.testing.assert_frame_equal(left,old,rtol=0,atol=2.e-13)
    for rec in recorded.values():rec.finish()
def gap():
    from v183 import gap as s
    original=s.load_rules
    folder=CACHE/'gap'
    rec=Scores('gap')
    prev=s.OUT/'.scratch'
    receipt=json.loads((prev/'trial.json').read_text())
    assert sha(prev/'offsets.npz')==receipt['offsets_sha256']
    with np.load(prev/'offsets.npz') as data:
        offsets={k:data[f'expensive_{k}'] for k in set(rec.cuts)}
    def load_rules():
        edge,ordered,shifts=original()
        def observe(b,p,t):
            base=ordered(b,p,t)
            cut=rec.cuts[rec.i]
            rec.add(base+offsets[cut],cut)
            return base
        return edge,observe,shifts
    with patch.object(s,'OUT',folder),patch.object(s,'load_rules',load_rules):
        s.main()
    new=json.loads((folder/'.scratch/trial.json').read_text())
    assert new==receipt
    rec.finish()
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,parents=True,mode=0o700)
    OUT.mkdir(exist_ok=True,parents=True)
    if len(sys.argv)>1 and sys.argv[1]=='freeze':gap()
    else:regular()
