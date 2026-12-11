"""Measure whether the original #10 exchange should happen after the downstream contextual adjustments."""
import json
from v47.posterior import ROOT,digest,reference,Boundary,frame,np,pd,frozen,compare40,write
from v46.protect import against45
from v10.tiny_contacts import probabilities
OUT=ROOT/'results_v57/boundary'
SPEC={'primary':'relocate','anchor':'V45',
      'motivation':'The original V15 exchange can go stale as context reorders candidates. Move the same exchange to the end. Hold fixed all residuals computed with the historical order. Also test removing the original exchange, and a conservative second pass only when V15 did not swap anything. No changes to thresholds or votes.',
      'acceptance':'Require positive early, D3, D4 and overall, >=3/5 D3 folds, positive odds-weighted late and total.'}
def experiment(file,spec,fn,out):
    setting={**spec,'sha256':digest(ROOT/file)}
    if (out/'choice.json').exists():assert json.loads((out/'choice.json').read_text())==setting
    write(out/'choice.json',setting)
    ref=reference();rows=[]
    for day in range(5):
        b=Boundary(day,labels=True)
        a,base,v40,v=frozen(b)
        pred=fn(b,a,base,v)
        rows.append(frame(b,dict(v40=v40,**pred),ref))
        del a,b
    compare40(pd.concat(rows,ignore_index=True),list(pred),out)
    against45(out,list(pred))
def exchange(b,v,block=None):
    d=b.d
    p=probabilities(d)
    seen=p[:,1]+p[:,2]
    z=np.lexsort((d.item,-v,d.group))
    r=v[z]
    conflict=(r[:-1]==r[1:])&(d.group[z[:-1]]==d.group[z[1:]])
    tied=np.r_[False,conflict]|np.r_[conflict,False]
    result=v.copy()
    top=np.full(len(b.starts),4)
    best=np.zeros(len(top),int)
    if block is not None:top[block]=99
    for rank in (10,11):
        i=np.flatnonzero(b.sizes>rank)
        low=b.starts[i]+9;high=b.starts[i]+rank
        x=z[low];y=z[high]
        votes=(d.raw[y]>d.raw[x]).sum(axis=1)
        keep=(votes>top[i])&(p[y,2]>p[x,2])&(seen[y]>seen[x])&~tied[low]&~tied[high]&((r[low]-r[high])<=.25)
        best[i[keep]]=y[keep];top[i[keep]]=votes[keep]
    qs=np.flatnonzero((top>=5)&(top<=8))
    left=z[b.starts[qs]+9];right=best[qs]
    result[left]=v[right];result[right]=v[left]
    return result
def variants(b,a,base,v):
    np.testing.assert_array_equal(exchange(b,b.v12),base)
    no_swap=v+(b.v12-base)
    changed=b.predict(.25)[1]
    return dict(relocate=exchange(b,no_swap),remove_swap=no_swap,second_pass=exchange(b,v,block=changed))
if __name__=='__main__':experiment('v57/boundary.py',SPEC,variants,OUT)
