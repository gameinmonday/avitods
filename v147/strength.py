"""Estimate conditional preposition effects without binding both shifts at V146's limits."""
from v146.fit import ROOT,np,pd,write,digest,trial,compare,anchor,training,minimize,SPEC as PRIOR,OUT as OLD
import json
OUT=ROOT/'results_v147/strength'
NAMES=['expanded','primary_only','constant']
SPEC=dict(primary='expanded',anchor='V142 with paired V146 separate comparison',source=digest(ROOT/'v146/fit.py'),
    hypothesis='The V146 estimate consistently exceeds its constraints. Keep logit shrinkage, relax the clipping limits and test if stronger effects are justified on mature dates.',
    rule='Use V146 top 16 softmax with sd .20 and bounds [−1,0] in score units on purpose and other licensed effects. Controls relax the purpose bound only or keep both at fixed V146 final limits. Constant is retrospective and has seen decisions on all dates.',
    schedule=PRIOR['schedule'],gate='Require positive D2, D3 3/5 folds, D4, late and all weighted and unweighted versus both V142 and V146. Check contacts. Dates reused. Constant descriptive only.')
def fit(history):
    if not history:return np.zeros(2),0.,np.zeros(2)
    x,y,width=map(np.concatenate,zip(*history))
    ix=width.cumsum()-width;g=np.add.reduceat(y,ix)
    def f(beta):
        v=x@beta
        v-=np.repeat(np.maximum.reduceat(v,ix),width)
        prob=np.exp(v)
        den=np.add.reduceat(prob,ix)
        reg=beta.copy();reg[0]=0.
        return g@np.log(den)-y@v+12.5*reg@reg,x.T@(prob*np.repeat(g/den,width)-y)+25*reg
    r=minimize(f,np.array([.65,0.,0.]),jac=True,method='L-BFGS-B',bounds=[(.3,2.),(-1.,1.),(-1.,1.)],options={'ftol':1e-12})
    assert r.success
    raw=r.x[1:]/r.x[0]
    return np.clip(raw,[-.86,-1.],[.14,0]),r.x[0],raw
class Exp:
    def __init__(self):self.data=[]
    def compute(self,day):
        hist=SPEC['schedule'][day]
        beta,slope,raw=fit([self.data[d] for d in hist])
        prev=json.loads((OLD/f'fit_{day}.json').read_text())['separate']['coefficient']
        np.testing.assert_allclose(prev,np.clip(raw,[-.30,-.14],[.14,0]),atol=5e-7,rtol=0)
        d=dict(expanded=beta.tolist(),primary_only=[beta[0],prev[1]],constant=[-.30,-.14])
        write(OUT/f'fit_{day}.json',dict(dates=hist,raw=raw.tolist(),choices=d,slope=slope))
        print('date',day,'estimated',raw,flush=True)
        return d
    def __call__(self,b,a,z):
        base,prior,role,code=anchor(b,a,z)
        h=np.repeat(np.logical_or.reduceat(role==1,b.starts),b.sizes)
        valid=h&(role==2)&(a[:,8]==0)
        x=np.column_stack([valid&(code>=2),valid&(code==1)])
        d=self.compute(b.d.name)
        self.data.append(training(b,base,x,16))
        return {k:base+x@v for k,v in d.items()}
def previous():
    f=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    m=pd.read_csv(OLD/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    f['v146']=m.loc[f.query_index,'separate'].to_numpy()
    rows=[]
    for day,q in [*f.groupby('day'),('all',f),('late',f[f.day>=3]),('contacts',f[f.n_contacts>0]),*[(f'd3_{k}',g) for k,g in f[f.day==3].groupby('fold')]]:
        for n in NAMES:
            delta=q[n]-q.v146
            rows.append(dict(day=day,model=n,candidate=q[n].mean(),v146=q.v146.mean(),delta=delta.mean(),shift=np.average(delta,weights=q.pooled_odds.clip(.2,5.)),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    pd.DataFrame(rows).to_csv(OUT/'vs_v146.csv',index=False)
if __name__=='__main__':
    model=Exp()
    trial('v147/strength.py',SPEC,OUT,model,NAMES)
    model.compute('test')
    compare(OUT,NAMES)
    previous()
