"""Availability since the last recorded view in the same logical category."""
import numpy as np,pandas as pd
from v28.common import ROOT,array,restore,reference,frame,digest,compare28,write,Boundary
OUT=ROOT/'results_v30/fresh'
SPEC={'primary':'fresh','control':'first_day','idea':'A listing younger than the time since the last known view in its logical category was not available at that last view. A test-time history can be censored, hence an age cap and attenuation for long history gaps. No timezone correction inferred.',
      'scale':.165,'age_hours':'max through hour 12, no contribution at 48h. Use only when current user history is known and previous views of the exact item are absent.',
      'control_rule':'Same absolute time decay for every new listing regardless of history, no previous views of the exact item.',
      'check':'Compare both against V27. Require primary to beat control and V27 on both late dates and shifted pool.'}
def signals(a):
    age=np.maximum(0.,a[:,2].astype(float))*24
    last=np.nan_to_num(a[:,12],nan=0.)
    history=(a[:,6]==1)&(a[:,9]>0)
    eligible=(a[:,8]==0)
    first=SPEC['scale']*np.interp(age,[0,12,24,48],[1,1,.35,0])*eligible
    recent=np.interp(last,[0,48,120,180],[1.,1.,.55,.3])
    availability=history*(last>age)
    return dict(fresh=first*availability*recent,first_day=first)
def main():
    write(OUT/'choice.json',{**SPEC,'sha256':digest(ROOT/'v30/fresh.py')})
    ref=reference()
    rows=[]
    for day in range(5):
        b=Boundary(day,labels=True)
        v=restore(b)[0]
        updates=signals(array(b))
        rows.append(frame(b,dict(v27=v,**{k:v+s for k,s in updates.items()}),ref))
        del b
    compare28(pd.concat(rows,ignore_index=True),list(updates),OUT)
if __name__=='__main__':main()
