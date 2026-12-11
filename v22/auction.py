"""Combine independently motivated return and batch corrections with V21, without retuning on late days."""
import numpy as np
from v19.offer import components
from v19.bench import ROOT,array,run
from v21.fatigue import variants as exposure

SPEC=dict(primary='supply',variables=['bulk','revisit','supply','corroborated'],
          prior='Use the two individual positive early V19 corrections. Flat ablations were reviewed on D3-4 earlier. This combination is exploratory.',
          alternative='Stronger batch penalty only for corroborated batches with multiple nearby listings or identical prices. Keep revisit correction.')
def variants(b,base):
    x=exposure(b,base)['selective']
    a=array(b)
    sh=array(b,'offer_shape','v2/cache')
    groups=components(a,sh)
    bulk=groups['bulk'];again=groups['revisit']
    concentrated=(sh[:,2]>=np.log(3)-1e-5)|(sh[:,13]==1)
    return dict(selective=x,bulk_after=x+bulk,return_after=x+again,supply=x+bulk+again,
                corroborated=x+np.where(concentrated,1.35*bulk,0)+again)
if __name__=='__main__':run(__file__,ROOT/'results_v22/auction',SPEC,variants)
