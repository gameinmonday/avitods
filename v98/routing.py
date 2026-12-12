"""Fit the V24 coefficients on day zero cross-predictions, using only the D0/D4 domain classifier."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from v19.bench import ROOT,write,digest
from v24.transport import pairs,make,fit,row_weights,Boundary
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--directory',type=Path,required=True)
    dest=cli.parse_args().directory.resolve()
    fold=Path((dest/'.isolated98').read_text())
    source=dest/'results_v27/domain'
    summary=json.loads((source/'report.json').read_text())
    ratio=np.load(source/'train.npy')
    b=Boundary(0,labels=True)
    np.testing.assert_array_equal(b.d.rows,np.load(fold/'provenance/train_rows.npy'))
    np.testing.assert_array_equal(b.d.y,np.load(dest/'cache/y_train.npy'))
    np.testing.assert_array_equal(b.starts,np.r_[0,1+np.flatnonzero(np.diff(np.load(dest/'cache/g_train.npy')))])
    assert len(ratio)==len(b.starts)==summary['train']
    ref=pd.DataFrame(dict(query_index=b.d.group[b.starts],pooled_odds=ratio))
    v,x,cols=make(b)
    z,t,w=pairs(b,v,x)
    unweighted=fit([(z,t,w)])
    expect=json.loads((dest/'results_v23/contrast/day2.json').read_text())
    assert list(expect)==['gap',*cols]
    np.testing.assert_allclose(unweighted,list(expect.values()),atol=1e-12,rtol=0)
    factors=row_weights(b,v,ref)
    coef=fit([(z,t,w*factors/np.average(factors,weights=w))])
    obj=dict(domain=summary,train_odds=digest(source/'train.npy'),training_days=[0],pairs=len(t),coefs=dict(zip(['gap',*cols],coef.tolist())))
    write(dest/'v98/weights.json',obj)
    write(ROOT/'results_v98/gap/weights.json',obj)
    print('D0 weighted pair count',len(t),flush=True)
if __name__=='__main__':main()
