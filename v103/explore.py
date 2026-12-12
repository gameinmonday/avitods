"""Inspect D0-2 only. Observed vs equal-query softmax V81 gain for transitions."""
from v103.transition import ROOT,np,changes,baseline,write,infer,OUT
from v47.posterior import frozen,Boundary,PreparedNDCG
import pandas as pd
from scipy.optimize import minimize_scalar

def probe(day):
    b=Boundary(day,labels=True)
    a,base,v40,v=frozen(b)
    z,_=baseline(b,a,base,v)
    w=z+changes(b.d.group,a)[0]['two_days']
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    d=infer(b,a)
    ix=(d['support']>0)&np.repeat(m.ideal>0,b.sizes)
    y=b.d.y/np.repeat(m.ideal.clip(1),b.sizes)
    total=np.add.reduceat(y,b.starts)
    def mass(beta):
        s=np.exp(beta*w)
        return s*np.repeat(total/np.add.reduceat(s,b.starts),b.sizes)
    temp=minimize_scalar(lambda t: -np.log(mass(t)[ix])@y[ix],bounds=(0.,2.),method='bounded').x
    frame=pd.DataFrame({k:v[ix] for k,v in d.items()})
    frame['actual']=y[ix]
    frame['expected']=mass(temp)[ix]
    frame['group']=b.d.group[ix]
    frame['day']=day
    frame['seen']=a[ix,8]>0
    frame['price']=a[ix,23]
    frame['pct']=a[ix,16]
    frame['age']=a[ix,28]
    print(day,temp,len(frame),frame.group.nunique(),flush=True)
    return frame
def main():
    x=pd.concat([probe(i) for i in range(3)])
    x['resid']=x.actual-x.expected
    x['in_any']=True
    x['changed']=x['query']==0
    x['same']=~x.changed
    x['removed']=x.enter==0
    x['incoming']=~x.removed
    records=[]
    for col in ('p','a'):
        for group in ('shift','cross'):
            score=x[col+group]
            label=col+group
            for social in ['in_any','changed','same','incoming','removed']:
                for pred,val in {'rank':x[col+'pos'],'prev':x[col+'prev'],'new':x.enter,'pctr':x.pct}.items():
                    for direction,selected in [('down',score<-.35),('steady',score.abs()<=.35),('up',score>.35)]:
                        ix=selected&x[social]
                        u=x.loc[ix]
                        di=(val[ix]*u.resid).groupby(u.group).sum()
                        if di.std():
                           records.append((label,social,pred,direction,len(di),u.actual.sum(),di.sum(),di.sum()/(di.std()*np.sqrt(len(di)))))
    report=pd.DataFrame(records,columns=['shift','cohort','feature','direction','queries','gain','residual','z'])
    OUT.mkdir(exist_ok=True,parents=True)
    report.to_csv(OUT/'exploration.csv',index=False)
    print(report.loc[report.z.abs()>=1.8].round(2).to_string(index=False))
if __name__=='__main__':main()
