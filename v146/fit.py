"""Estimate a title penalty on strictly earlier mature slates, with explicit shrinkage."""
from scipy.optimize import minimize
from v146.baseline import ROOT,np,pd,write,digest,trial,compare,anchor,PreparedNDCG
OUT=ROOT/'results_v146/calibration'
NAMES=['purpose','separate','all_items']
SPEC=dict(primary='purpose',anchor='V142 purpose',base=digest(ROOT/'v146/baseline.py'),
   hypothesis='A fixed discount for the purpose of another product can be calibrated from the target mass actually allocated to these titles on past slates.',
   rule='Train softmax on target / IDCG with scores from V142 frozen. Use shared temperature on all eligible slates and one extra log odds shift on purpose. Controls split purpose and other compatible prepositions or fit all items. Center log odds shift at 0, sd .20. Absolute incremental correction clipped to .30 for purpose and .14 for other mentions. No positive boosts.',
   schedule={'0':[],'1':[],'2':[0],'3':[0,1],'4':[0,1,2],'test':[0,1,2,3,4]},
   gate='Positive relative to V142 on day 2, D3, D4, D3 in 3+ of 5, late, all, weighted late and all. Then check stress, gap, contacts. Reused historical dates.')
def training(b,score,signals,limit):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    keep=m.ideal>0
    order=np.lexsort((b.d.item,-score,b.d.group))
    width=np.minimum(b.sizes[keep],limit)
    offset=np.cumsum(width)-width
    ix=order[np.repeat(b.starts[keep]-offset,width)+np.arange(width.sum())]
    mass=b.d.y[ix]/np.repeat(m.ideal[keep],width)
    x=np.column_stack([score[ix],signals[ix]])
    return x,mass,width
def fit(data,n):
    if not data:return np.zeros(n),0.
    x,mass,width=map(np.concatenate,zip(*data))
    x=x[:,:n+1]
    offset=np.cumsum(width)-width
    totals=np.add.reduceat(mass,offset)
    def loss(beta):
        score=x@beta
        score-=np.repeat(np.maximum.reduceat(score,offset),width)
        u=np.exp(score)
        den=np.add.reduceat(u,offset)
        prob=u*np.repeat(totals/den,width)
        reg=beta.copy();reg[0]=0.
        return totals@np.log(den)-mass@score+12.5*(reg@reg),x.T@(prob-mass)+25*reg
    r=minimize(loss,np.r_[.65,np.zeros(n)],method='L-BFGS-B',jac=True,bounds=[(.3,2.)]+[(-1.,1.)]*n,options={'ftol':1e-12})
    assert r.success,r.message
    return np.clip(r.x[1:]/r.x[0],[-.30,-.14][:n],[.14,0][:n]),r.x[0]
class Experiment:
    def __init__(self):self.history=[]
    def fit(self,day):
        row={}
        past=SPEC['schedule'][day]
        for name,limit,n in zip(NAMES,[16,16,1000],[1,2,1]):
            beta,slope=fit([self.history[j][limit] for j in past],n)
            row[name]=dict(dates=past,coefficient=beta.tolist(),slope=slope,effective_penalty=.14-beta[0])
        write(OUT/f'fit_{day}.json',row)
        print(day,row,flush=True)
        return row
    def __call__(self,b,a,z):
        base,prior,role,code=anchor(b,a,z)
        head=np.repeat(np.logical_or.reduceat(role==1,b.starts),b.sizes)
        eligible=(role==2)&head&(a[:,8]==0)
        cols=np.column_stack([eligible&(code>=2),eligible&(code==1)])
        np.testing.assert_array_equal(base,prior-.14*cols[:,0])
        pred={}
        for name,value in self.fit(b.d.name).items():
            coef=value['coefficient']
            pred[name]=base+cols[:,:len(coef)]@coef
        self.history.append({cut:training(b,base,cols,cut) for cut in [16,1000]})
        return pred
if __name__=='__main__':
    model=Experiment()
    trial('v146/fit.py',SPEC,OUT,model,NAMES)
    model.fit('test')
    compare(OUT,NAMES)
