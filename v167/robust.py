"""Joint intervals with selection through V163, and single-cluster fragility of small gains."""
import json
import numpy as np
import pandas as pd
from v163.compare import ROWS,ROOT
from v158 import simultaneous as s
from v21.compare import load
OUT=ROOT/'results_v167/selection'
SELECTED='V161/vintage/repeated'

def matrix():
    info,y,codes,labels=s.matrix()
    extra=[]
    for v,key,label in ROWS:
        if v<=156:continue
        path,name=key.rsplit('/',1)
        f=pd.read_csv(ROOT/f'results_v{v}/{path}/per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[info.index]
        np.testing.assert_array_equal(info.day,f.day)
        score=f[name].to_numpy()
        assert len(score)==31292 and np.isfinite(score).all()
        assert abs(load(v,key)['all']['candidate']-score.mean())<2e-10
        extra.append(score);codes.append(f'V{v}/{key}');labels.append(label)
    return info,np.column_stack([y,*extra]),codes,labels

def inspect(info,x,codes,period):
    groups=pd.factorize(pd.MultiIndex.from_frame(info[['day','component']]))[0]
    days=info.day.to_numpy()
    out=[]
    for ref in ['99/1','V3','V109/combined/veto','V146/calibration/separate','V150/combination/both']:
        delta=x[:,codes.index(SELECTED)]-x[:,codes.index(ref)]
        sizes=np.bincount(groups)
        sums=np.bincount(groups,weights=delta)
        leave=(delta.sum()-sums)/(len(delta)-sizes)
        day_out=[float(np.mean(delta[days!=d])) for d in np.unique(days)]
        pos=np.sort(sums[sums>1e-14])[::-1]
        remaining=delta.sum()-np.cumsum(pos)
        flips=np.flatnonzero(remaining<=1e-14)
        out.append(dict(period=period,reference=ref,delta=delta.mean(),wins=int((delta>1e-14).sum()),losses=int((delta<-1e-14).sum()),
            days_remaining_min=min(day_out),days_remaining_max=max(day_out),leave_cluster_min=leave.min(),leave_cluster_max=leave.max(),
            clusters_won=len(pos),clusters_lost=(sums<-1.e-14).sum(),top_share_of_net=pos[0]/delta.sum(),
            gains_to_remove_until_nonpositive=int(flips[0]+1) if len(flips) else None))
    return out

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    info,y,codes,labels=matrix()
    table=[];meta={};checks=[]
    for period,mask in [('all',info.day>=0),('late',info.day>=3)]:
        t,meta[period]=s.analyze(info[mask],y[mask],codes,labels,period)
        table.append(t[t.candidate.isin([SELECTED,'V161/vintage/established','V162/audience/conflict','V150/combination/both'])])
        checks.extend(inspect(info[mask],y[mask],codes,period))
    f=pd.concat(table,ignore_index=True)
    f.to_csv(OUT/'bands.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'fragility.csv',index=False)
    pd.DataFrame(dict(code=codes,label=labels)).to_csv(OUT/'models.csv',index=False)
    meta.update(seed=s.SEED,replicates=s.REPEATS,scope='The V158 procedure on all 109 to 163 variants plus 99/1 and V3. Pointwise in window. No adjustment for prior attempts or later trials. Deletion counts are descriptive leverage diagnostics at fixed scores, without retraining.')
    (OUT/'design.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(f[f.candidate==SELECTED][['period','reference','delta','joint_low','joint_high','adjusted_p']].to_string(index=False))
if __name__=='__main__':main()
