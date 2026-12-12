"""Use the V158 familywise threshold on all paired hypotheses through V251."""
from unittest.mock import patch
from v167 import robust
from v158 import simultaneous
from v257.compare import ROOT,ROWS
from v27.uncertainty import ci,student_t
import json
import pandas as pd
import numpy as np
OUT=ROOT/'results_v257/adjusted'
TARGETS=['V235/roles/penalty','V236/order/majority','V237/exchange/mean','V238/slate/posterior',
         'V240/order/demand','V241/guard/double','V242/order/firm','V244/intent/unanimous','V245/ablation/stop',
         'V246/regime/mixed','V248/stack/penalty','V248/stack/local','V248/stack/minority',
         'V249/reverse/both','V251/stack/majority','V251/stack/double']
ANCHORS=['99/1','V3','V109/combined/veto','V161/vintage/repeated','V183/families/expensive',
         'V201/sequence/follow','V209/combined/joint','V222/vote/six','V225/stack/memory',
         'V229/families/tree','V229/families/net','V235/roles/penalty','V240/order/demand','V248/stack/penalty']
def run():
    with patch.object(robust,'ROWS',ROWS):
        info,y,codes,labels=robust.matrix()
    OUT.mkdir(exist_ok=True,parents=True)
    estimates=[];windows={}
    for period,mask in [('all',info.day>=0),('late',info.day>=3)]:
        tab,meta=simultaneous.analyze(info[mask],y[mask],codes,labels,period)
        windows[period]=meta
        idx=pd.MultiIndex.from_frame(info[mask][['day','component']])
        label=pd.factorize(idx,sort=False)[0]
        n=int(mask.sum())
        for k in TARGETS:
            for anchor in ANCHORS:
                if anchor==k:continue
                d=y[mask,codes.index(k)]-y[mask,codes.index(anchor)]
                g=np.bincount(label,weights=d-d.mean())
                se=np.sqrt((g@g)*len(g)/(len(g)-1))/n
                bound=se*meta['critical']
                c=ci(d,np.ones(n),label)
                radius=student_t.ppf(.975,len(g)-1)*se
                np.testing.assert_allclose(c['ci95'],[d.mean()-radius,d.mean()+radius],atol=1e-15,rtol=0)
                if anchor=='99/1':
                    before=tab[(tab.candidate==k)&(tab.reference==anchor)].iloc[0]
                    np.testing.assert_allclose([d.mean()-bound,d.mean()+bound],[before.joint_low,before.joint_high],atol=3e-13,rtol=0)
                estimates.append(dict(period=period,model=k,ref=anchor,n=n,delta=d.mean(),point_low=c['ci95'][0],point_high=c['ci95'][1],
                       joint_low=d.mean()-bound,joint_high=d.mean()+bound,wins=int((d>1e-14).sum()),losses=int((d< -1e-14).sum())))
    f=pd.DataFrame(estimates)
    f.to_csv(OUT/'paired.csv',index=False)
    pd.DataFrame(dict(key=codes,label=labels)).to_csv(OUT/'models.csv',index=False)
    meta=dict(windows=windows,seed=simultaneous.SEED,simulations=simultaneous.REPEATS,procedure='V158 cluster Gaussian multiplier across pairs within each period at fixed predictions. Prior development on these dates and drift are not covered.')
    (OUT/'design.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(f.query("period=='all' and ref in ['99/1','V161/vintage/repeated']").round(7).to_string(index=False))
if __name__=='__main__':run()
