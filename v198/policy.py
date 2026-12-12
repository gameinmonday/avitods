"""V198 adapter for a continuous V183 score under each history mask."""
import numpy as np
from v197.cache import codes
from v187.permuted import changes
from v198.slate import rerank,NAMES,OUT
class Policy:
    num=198
    names=NAMES
    trial=OUT
    preserve_ten=True
    returns_ranks=True
    sources=['v198/policy.py','v198/slate.py','v197/cache.py','v187/permuted.py','v187/units.py']
    def prepare(self,b,a,cut):
        # The isolated D4 input is encoded in the original train row order as well.
        assert b.d.name in ('3','4')
        x=codes()[b.d.rows]
        d=changes(b,a,x)
        flags={k:d[k]!=0 for k in self.names}
        assert all(np.isin(v,[0.,-.1]).all() for v in d.values())
        return flags,np.logical_or.reduce(list(flags.values()))
    def predict(self,b,a,base,aux,heads,ix):
        return {k:rerank(b,base,-.1*aux[k][ix]) for k in self.names}
