"""Frozen V239 study with a matched no-transfer control."""
from v239.hybrid import (OUT as HOME,ROOT,DIR,np,pd,torch,current,write,digest,load,subset,proposal,
                         inputs,forecasts,assess,forecast,priors,graph,PreparedNDCG)
from v239.early import skill
from v239.policy import decompose,evidence,context,apply
from v237.model import DAYS
from v237.summary import summarize
from v233.base import trial,paired,cold,observe
import resource
OUT=HOME/'transfer'
NAMES=['joint','control','affirm','decisive']
SOURCES=['v239/diagnose.py','v239/material.py','v239/model.py','v239/policy.py','v239/tests.py','v239/train.py',
         'v239/early.py','v239/hybrid.py','v238/checks.py','v238/model.py','v238/assign.cpp','v238/assign.py',
         'v238/refine.py','v238/material.py','v237/model.py','v237/diagnose.py','v233/base.py',
         'results_v239/screen.csv','results_v239/hybrid.csv','results_v238/slate/choice.json',
         *[f'results_v239/learn/{key}_{h}.json' for key in ['model','subset'] for h in [1,2,3]]]
SPEC=dict(anchor='Continuous V225',primary=NAMES[0],choices=NAMES,sources={p:digest(ROOT/p) for p in SOURCES},
    schedule={str(k):list(v) for k,v in DAYS.items()},gap=[0],
    model='Five paired random initializations, exponential query bootstrap. A 303-parameter encoder, SiLU hidden layer of width 10 and three bounded outputs. Joint conditional likelihood on the top ten, clicked-set contact allocation, auxiliary prior repeated-vs-once allocation among historically viewed items. Control drops the last loss. No direct view fields or model forecasts enter the shared encoder.',
    rationale='D0–2 diagnostics: repeat-view and contact effects opposed on within-query price rank. Sixteen standalone comparisons and twelve neural reviews of V238 posterior on D1–2. Joint retains 1757 of 3006 swaps and gains 131.72e-6 against V225 vs 115.11e-6 for V238; control gains 123.90e-6. Late outcomes of V238 known when designing this new comparison.',
    rule='Joint retains a V238 posterior swap only when both ensemble action log odds and contact log odds increase. Control is the identical policy without the repeat objective. Affirm tests contact agreement alone. Decisive is the standalone utility policy where contact evidence is positive by one ensemble SD and predicted repeated-view propensity is lower by one SD.',
    gate='Positive D0–2, D3 including at least three parts, D4, full, late, weighted full and late, D0->4, contact and masking checks. All dates exploratory.')

def neural(b,s,v,x,h,model,method):
    net=forecast(x,model[method])
    result=assess(b,s,v,h,net)
    if method=='control':return dict(control=result['joint']),net
    prior=priors(b,s,h)
    t=decompose(b,s,prior,context(b,h),model['table'],net)
    ev=evidence(b,s,t,prior,net)
    result0=apply(b,s,ev,'decisive')[0]
    return dict(joint=result['joint'],affirm=result['affirm'],decisive=result0),net
class Job:
    def __init__(self):
        self.skills=[];self.info=[]
    def evaluate(self,b,a,s,gap=False):
        day=int(b.d.name);name='gap' if gap else str(day)
        length=1 if gap else min(day,3)
        if not length:return {k:s.copy() for k in NAMES}
        h=forecasts(b,gap)
        model=load(length)
        v=proposal(b,a,s,h,subset(length))
        x=inputs(b,a)
        output={}
        for method in ['multi','control']:
            scores,pred=neural(b,s,v,x,h,model,method)
            output.update(scores)
            self.skills.extend(skill(b,a,s,h,pred,method,name))
            del pred
        # From here on labels are used solely for diagnostic checks.
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=m.ideal>0
        data=ROOT/'results_v238/slate'/('gap_query.csv.gz' if gap else 'per_query.csv.gz')
        exact=pd.read_csv(data,float_precision='round_trip').set_index('query_index').loc[m.group_ids[ok],'posterior']
        actual=observe(b,m,ok,v)[:,0] if gap else m.per_query(v)[ok]
        np.testing.assert_array_equal(actual,exact)
        _,r=graph(b,s)
        for key,p in dict(v238=v,**output).items():
            _,new=graph(b,p)
            assert np.all(abs(new-r)<=1) and np.all((new<10)==(r<10))
            if key!='decisive':assert np.all((p==v)|(p==s))
            self.info.append(dict(day=name,model=key,exchanges=int((r!=new).sum()//2),
              queries=int(np.logical_or.reduceat(r!=new,b.starts).sum()),
              touched=int(((r!=new)&(b.d.y==3)).sum())))
        print(name,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        return {k:output[k] for k in NAMES}
    def __call__(self,b,a,z):return self.evaluate(b,a,current(b,a,z))
    def gap(self,b,a,s):return self.evaluate(b,a,s,True)
def validate():
    t=pd.read_csv(HOME/'hybrid_daily.csv')
    t=t[(t.term=='joint')|((t.term=='affirm')&(t.network=='multi'))].copy()
    t.loc[t.network=='control','term']='control'
    u=pd.read_csv(HOME/'screen_daily.csv').query("term=='decisive' and first==1")
    expected=pd.concat([t,u],ignore_index=True).set_index(['day','term']).sort_index()
    actual=pd.read_csv(OUT/'actions_vs_v225.csv').query('0<day<3').set_index(['day','name']).sort_index()
    np.testing.assert_array_equal(expected.index.values,actual.index.values)
    np.testing.assert_allclose(expected.gain,actual.weighted_opens+actual.weighted_contacts,rtol=0.,atol=2.e-12)
    np.testing.assert_allclose(expected.contact,actual.weighted_contacts,rtol=0.,atol=2.e-12)
    print('D1–2 NDCG and contact components agree.',flush=True)
def main():
    torch.set_num_threads(1)
    job=Job()
    OUT.mkdir(exist_ok=True,parents=True)
    trial('v239/study.py',SPEC,OUT,job,NAMES)
    paired(OUT,NAMES)
    validate()
    cold(OUT,job.gap)
    pd.DataFrame(job.skills).to_csv(OUT/'diagnostic.csv',index=False)
    pd.DataFrame(job.info).to_csv(OUT/'coverage.csv',index=False)
    summarize(OUT)
if __name__=='__main__':main()
