"""The fixed reranker uses no learned labels or unit conversions."""
import numpy as np
NAMES=['demand','bargain','rich','discount']
def changes(a,x):
    # Columns are defined by v240.build.FEATURES.
    ok=(x[:,0]>=5)&(a[:,1]>0)&(a[:,8]==0)
    strong=x[:,16]>=.75
    deal=.10*(ok&strong&(x[:,10]<=.25))
    penalty=-.10*(ok&strong&(x[:,10]>=.75))
    cheap=.10*(ok&(np.log(np.maximum(1.,a[:,1].astype(float)))-x[:,8].astype(float)< -1.))
    return dict(demand=deal+penalty,bargain=deal,rich=penalty,discount=cheap)
def order(b,s,delta):
    rank=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    original=np.lexsort((b.d.item,-s,b.d.group))
    result={}
    for k,d in delta.items():
        low=0 if k=='discount' else 1
        inside=(rank>=low)&(rank<10)
        keep=original[inside]
        moved=original.copy()
        local=np.lexsort((b.d.item[keep],-(s[keep]+d[keep]),b.d.group[keep]))
        moved[inside]=keep[local]
        out=np.empty(len(s),float)
        out[moved]=-rank
        np.testing.assert_array_equal(out[original[~inside]],-rank[~inside])
        result[k]=out
    return result
