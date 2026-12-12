"""Audit early V109 expected vs actual normalized gain by feature bin."""
from v47.posterior import frozen,Boundary,PreparedNDCG,np,pd
from v114.ablate import decompose,ROOT
from v19.bench import array
from scipy.optimize import brentq
OUT=ROOT/'results_v121/early'
def one(day):
    b=Boundary(day,labels=True)
    a,base,_,v=frozen(b)
    score=decompose(b,a,base,v)[0]['v109']
    sh=array(b,'offer_shape','v2/cache')
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=(m.ideal>0)&(b.sizes>=10)
    top=np.lexsort((b.d.item,-score,b.d.group))
    width=np.minimum(16,b.sizes[ok]);offset=np.cumsum(width)-width
    ix=top[np.repeat(b.starts[ok]-offset,width)+np.arange(width.sum())]
    actual=b.d.y[ix]/np.repeat(m.ideal[ok],width)
    total=np.add.reduceat(actual,offset)
    def expected(t):
        x=np.exp(score[ix]*t)
        return x*np.repeat(total/np.add.reduceat(x,offset),width)
    t=brentq(lambda r:score[ix]@(actual-expected(r)),.01,2.)
    x=a[ix].astype(float);s=sh[ix].astype(float)
    def bins(a,*z):return np.searchsorted(z,a)
    f=pd.DataFrame(dict(day=day,actual=actual,pred=expected(t),contact=(b.d.y[ix]==3)*3./np.repeat(m.ideal[ok],width),
         raw=bins(x[:,0],0,.015,.03,.06,.095,.12,.15,.175,.20,.25,.30,.4,.6),relative=bins(x[:,22],.1,.2,.35,.5,.6,.7,.8,.9,.95,.99,.999),
         rawrank=bins((1-x[:,16])*x[:,15],.2,1.2,2.2,4.2,8.2,12.2,16.2,20.2,30.2),
         price=bins(x[:,1],0,1,10,50,100,250,500,1000,2000,5000,10000,30000,60000,1e5,1e6),
         share=bins(x[:,41]*x[:,15],1.5,2.5,3.5,4.5,6.5,9.5,20.5),
         fraction=bins(x[:,41],.025,.05,.1,.2,.3,.5,.7,.9,.99),loc=bins(x[:,35],.03,.05,.1,.2,.3,.5,.7,.9,.99),
         pcrank=bins(x[:,23],.1,.2,.3,.4,.5,.6,.7,.8,.9,.99),age=bins(x[:,2],.05,.2,.4,.7,1.,1.5,2.,3.,5.,7.,10.,15.,20.,28.,31.,45.,60.,90.,180.,365.),
         sec=bins(np.expm1(s[:,0])*60,0,5,15,30,60,90,180,300,600,1200,1800,3600,7200,14400,86400),
         near=bins(np.expm1(s[:,2]),.5,1.5,2.5,3.5,4.5,6.5,9.5),
         budget=bins(x[:,14],-3,-2,-1,-.6,-.3,-.1,-.001,0,.1,.3,.6,1.,2.,3.,30),
         round=s[:,4],roundfrac=bins(s[:,5],0,.25,.4,.5,.6,.7,.8,.9,.99),
         user=bins(x[:,8],0,1,2,3,4,5,8,12), rec=bins(x[:,10],1,4,8,12,20,24,36,48,72,96,120,144,168,999),
         hist=bins(x[:,9],0,1,2,4,8,16,32,64,128,256,512,1024),used=bins(x[:,11],0,.01,.03,.05,.1,.2,.35,.5,.75,.9,.99),
         end9=s[:,6],end99=s[:,7],end95=s[:,8],samebucket=s[:,13]))
    print(day,t,flush=True)
    return f
def main():
    f=pd.concat([one(d) for d in range(3)])
    rows=[]
    for k in f.columns[4:]:
        g=f.groupby(k)[['actual','pred','contact']].sum()
        g['z']=(g.actual-g.pred)/np.sqrt(g.pred)
        g['ratio']=g.actual/g.pred
        d=f.groupby([k,'day'])[['actual','pred']].sum()
        g=g.join(((d.actual-d.pred)/np.sqrt(d.pred)).unstack('day')).reset_index().rename(columns={k:'bin'})
        g['feature']=k
        rows.append(g)
    out=pd.concat(rows)
    OUT.mkdir(exist_ok=True,parents=True)
    out.to_csv(OUT/'early.csv',index=False)
    print(out[out.pred>=10].sort_values('z',key=abs,ascending=False).round(2).head(24).to_string(index=False))
if __name__=='__main__':main()
