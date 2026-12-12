"""D0-only scores on D4, keeping the prior-view anchors fixed in position."""
from unittest.mock import patch
from pathlib import Path
from v176.gap import base,old,ROOT,block
from v177.anchors import lock,NAMES
OUT=ROOT/'results_v177/gap'
if __name__=='__main__':
    b,z,delta=base()
    a=block(4)[1]
    updates=lock(b,a,z,z+delta)
    OUT.mkdir(exist_ok=True,parents=True)
    with patch.multiple(old,NAMES=NAMES,OUT=OUT):
        old.evaluate(Path('/tmp/scoring98'),b,dict(v161=z,specific=z+delta,**updates),dict(source='V171 D0 replay, preserve the positions of historically viewed listings'))
