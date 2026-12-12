"""Frozen ranking choices using a joint subset model for V225."""
from v238.refine import contrasts
from v238.early import (OUT as HOME,ROOT,pd,np,fit,components,variants,inputs,history,record,context,forecasts,
                         current,dataset,write,rank,PreparedNDCG,perf_counter,report,metrics)
from v233.base import trial,paired,cold,digest
from v237.summary import summarize
from v237.model import DAYS
import resource

OUT=HOME/'slate'
NAMES=['unanimous','posterior','promote','corroborated','mark']
FILES=['v238/assign.cpp','v238/assign.py','v238/material.py','v238/model.py','v238/early.py','v238/refine.py',
    'v238/tests.py','v237/model.py','v237/diagnose.py','v233/base.py','results_v238/screen.csv','results_v238/refined.csv']
SPEC=dict(anchor='Continuous V225',primary=NAMES[0],choices=NAMES,sources={p:digest(ROOT/p) for p in FILES},
    schedule={str(k):list(v) for k,v in DAYS.items()},gap=[0],
    model='Exact conditional likelihood for mutually exclusive unmarked, opening, contact assignments given query action counts. Two 26-parameter vectors. Weight the training log likelihood by 1/IDCG, use Gaussian priors. Laplace covariance via observed information. Predict marginal values by integrating over an empirical smoothed prior on counts, up to 10 actions and 3 contacts. Never use true counts at prediction.',
    effects='Compare expected normalized utility with all marks reset to opens for the same assignment (mark effect). Compare that neutral value to V225-only conditional action value (engagement). Log ratios divided by learned V225 slope and centered by activity.',
    rationale='D1–2 pooled. Primary +234.83e-6 from 168.42 and 306.40, direct contact +1.50e-6 on 23 contacts. Pair uncertainty control +115.11e-6. Single-sided promotion +187.55e-6 and contact +47.00e-6. Exploratory 18 policy/term cells and 8 refinements, selected before applying to the late days.',
    rules='Within V225 top ten. Primary is a maximum weight matching of adjacent pairs where both engagement and mark effects favor a lower neighbor, combined correction mark+0.25 engagement exceeds the V225 gap, and all three V6 seeds prefer it by conditional contact odds. Posterior replaces unanimity with the fitted relative contact contrast exceeding one posterior SD. Corroborated applies both whenever the signed effects agree for a row. Promote uses positive corroborated effects only. Mark ranks by mark effect only.',
    gate='Positive D0–2, D3 including at least 3/5 folds, D4, late and all. Inspect weighted late and all, direct contact, D0->4 and masked histories. No tuning on reused late dates.')

def predict(b,s,h,x,g,model):
    t=components(b,x,g,model)
    proposals={k:v for k,v in contrasts(b,s,t,x,h,model) if k in NAMES}
    for key in ['corroborated','mark']:
        proposals[key]=rank(b,s,variants(t)[key],'ten')
    return {k:proposals[k] for k in NAMES}

class Bench:
    def __init__(self):
        self.data=[];self.models={};self.holdout=[]
    def evaluate(self,b,a,s,gap=False):
        start=perf_counter()
        day=int(b.d.name);name='gap' if gap else str(day)
        previous=1 if gap else min(day,3)
        if previous and previous not in self.models:
            model=fit(self.data[:previous])
            self.models[previous]=model
            u=report(model)
            write(OUT/f'model_{previous}.json',u)
            print('fit',name,u['n'],u['contacts'],u['iterations'],perf_counter()-start,flush=True)
        h=forecasts(b,gap)
        g=context(b,h)
        x=inputs(b,a,s,h)
        if previous:
            model=self.models[previous]
            result=predict(b,s,h,x,g,model)
            self.holdout.extend(metrics(b,x,model,name))
        else:
            result={k:s.copy() for k in NAMES}
        if day<3:self.data.append(record(b,x,g))
        print('predicted',name,perf_counter()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        return result
    def __call__(self,b,a,z):return self.evaluate(b,a,current(b,a,z))
    def gap(self,b,a,s):return self.evaluate(b,a,s,True)

def check():
    before=pd.concat([pd.read_csv(HOME/'refined_daily.csv'),
        pd.read_csv(HOME/'screen_daily.csv').query("policy=='ten'")],ignore_index=True)
    before=before[before.term.isin(NAMES)].set_index(['day','term']).sort_index()
    after=pd.read_csv(OUT/'actions_vs_v225.csv').query('0<day<3').set_index(['day','name']).sort_index()
    assert len(before)==len(after)==2*len(NAMES)
    np.testing.assert_array_equal(before.index.values,after.index.values)
    np.testing.assert_allclose(before.gain,after.weighted_opens+after.weighted_contacts,atol=2.e-12,rtol=0.)
    np.testing.assert_allclose(before.contact,after.weighted_contacts,atol=2.e-12,rtol=0.)
    print('All D1–2 gains and contact deltas match both screens',flush=True)

def main():
    job=Bench()
    OUT.mkdir(exist_ok=True,parents=True)
    trial('v238/slate.py',SPEC,OUT,job,NAMES)
    paired(OUT,NAMES)
    check()
    cold(OUT,job.gap)
    pd.DataFrame(job.holdout).to_csv(OUT/'conversion.csv',index=False)
    summarize(OUT)
if __name__=='__main__':main()
