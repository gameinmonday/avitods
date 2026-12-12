"""V178 full gap with V161 scores and three independent probability arrays from the D0 replay."""
import json
from pathlib import Path
from unittest.mock import patch
from v173 import gap as old
from v178.edge import edge,NAMES
from v168.train import block,ROOT,np,digest
from types import SimpleNamespace as NS
OUT=ROOT/'results_v178/gap'
DIR=ROOT/'results_v171/gap/.scratch'
def base():
    b,_=block(4)
    group=np.load(ROOT/'cache/g_train.npy',mmap_mode='r')[b.d.rows]
    item=np.load(ROOT/'cache/item_train.npy',mmap_mode='r')[b.d.rows]
    b.d.group=group;b.d.item=item
    trial=json.loads((DIR/'trial.json').read_text())
    assert digest(DIR/'base_full.npy')==trial['base_full_sha256']
    assert digest(DIR/'adjustments.npz')==trial['history']['adjustments']
    z=np.load(DIR/'base_full.npy')
    with np.load(DIR/'adjustments.npz') as data:delta=data['specific_0']
    return b,z,delta
def main():
    b,z,delta=base()
    work=Path('/tmp/gap98')
    dst=Path('/tmp/scoring98')
    np.testing.assert_array_equal(b.d.rows,np.load(work/'provenance/test_rows.npy'))
    files=[work/f'gap_networks/{s}.npy' for s in (20262,67031,67049)]
    p=np.stack([np.load(path) for path in files])
    np.testing.assert_allclose(p.sum(2),1,atol=2.e-6,rtol=0)
    updates=edge(b,block(4)[1],z,z+delta,p)
    OUT.mkdir(parents=True,exist_ok=True)
    with patch.multiple(old,NAMES=NAMES,OUT=OUT):
        old.evaluate(dst,b,dict(v161=z,specific=z+delta,**updates),dict(heads={path.name:digest(path) for path in files}))
if __name__=='__main__':main()
