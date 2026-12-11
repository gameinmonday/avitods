"""Five-day and test-coverage receipt for the frozen V79 price-history experiment."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import json
from pathlib import Path
import pandas as pd
import numpy as np
from v79.price_anchor import ROOT,OUT,NAMES,corrections


def describe():
    report=json.loads((OUT/'against_v67.json').read_text())
    rows=[]
    for name in NAMES:
        stats=report[name]
        for period,c in [*[(f'day{d}',s) for d,s in stats['days'].items()],*[(r,stats[r]) for r in ('early','all','late')]]:
            rows.append(dict(variant=name,period=period,n=c['n'],v67=c['v67'],ndcg=c['candidate'],
                             delta=c['vs_v67']['mean'],low95=c['vs_v67']['ci95'][0],high95=c['vs_v67']['ci95'][1],
                             weighted_delta=c['weighted_vs_v67']['mean'],wins=c['wins'],losses=c['losses']))
    pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False,float_format='%.12g')
    days=np.load(ROOT/'cache/day_test.npy',mmap_mode='r'); a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r');g=np.load(ROOT/'cache/g_test.npy',mmap_mode='r')
    out={}
    for d in np.unique(days):
        ix=np.flatnonzero(days==d)
        _,stats=corrections(g[ix],a[ix]);out[str(d)]=dict(rows=len(ix),**stats)
    (OUT/'test_coverage.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':describe()
