"""Chronological and cold-start validation from the checked V225 score."""
from v237.model import ROOT,OUT as HOME,np,pd,forecasts,record,fit,report,variants,forecasts_for_pairs,pair_swaps,DAYS
from v237.early import evaluate_contact
from v233.base import current,trial,paired,cold,digest,write

OUT=HOME/'exchange'
NAMES=['mean','credible','strict','residual']
SPEC=dict(anchor='Continuous V225',primary=NAMES[0],choices=NAMES,
    inputs={p:digest(ROOT/p) for p in ['v237/model.py','v237/posterior.py','v237/diagnose.py','v237/early.py','v233/base.py','results_v237/screen.csv']},
    schedule={str(k):list(v) for k,v in DAYS.items()},gap=[0],
    rule='Adjacent pairs within the first ten rows, margin <=0.12. Fit the odds of a single action on the lower row and two IDCG ratios from earlier days. Use Bayesian model averaging for contact marks on held-out V6 action probabilities. Include covariance of shared cells. Choose a subset of disjoint swaps by dynamic programming.',
    contrasts='Primary expected value with no deduction, controls deduct 0.5 or 1 posterior standard deviation, residual subtracts the contribution of the original conditional forecast and deducts 0.5 SD.',
    motivation='Selected before a lookup correction. On the corrected D1–2 screen, mean inside top ten improved by 15.60e-6 and contact term by 13.71e-6 on nine changed contact slots and opposite day signs. Do not shift the cutoff. Original frozen choices and original summary retained for audit.',
    gate='Positive D0–2, D3 including at least 3/5 folds, D4, late, all, weighted late and all, direct contact term, D0->4 gap. Multiple reuse of existing validation dates.')
class Bench:
    def __init__(self):
        self.hist={};self.models={};self.metrics=[];self.info=[]
    def evaluate(self,b,a,s,gap=False):
        day=int(b.d.name)
        name='gap' if gap else str(day)
        previous=(0,) if gap else DAYS[day]
        hp=forecasts(b,gap)
        if previous:
            if previous not in self.models:
                model=fit([self.hist[d] for d in previous])
                self.models[previous]=model
                write(OUT/f'model_{len(previous)}.json',report(model))
            model=self.models[previous]
            t=forecasts_for_pairs(b,a,s,hp,model)
            v=variants(t)
            bundle={}
            for key in NAMES:
                bundle[key],info=pair_swaps(b,s,t,v[key],1,9)
                self.info.append(dict(day=name,model=key,queries=info['queries'],exchanges=info['exchanges']))
            item=record(b,a,s,hp)
            self.metrics.extend(evaluate_contact(item,model,name))
        else:
            bundle={key:s.copy() for key in NAMES}
            item=record(b,a,s,hp)
        if day<3:self.hist[day]=item
        print(name,previous,flush=True)
        return bundle
    def __call__(self,b,a,z):return self.evaluate(b,a,current(b,a,z))
    def gap(self,b,a,s):return self.evaluate(b,a,s,True)

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    job=Bench()
    trial('v237/exchange.py',SPEC,OUT,job,NAMES)
    paired(OUT,NAMES)
    cold(OUT,job.gap)
    pd.DataFrame(job.info).to_csv(OUT/'coverage.csv',index=False)
    m=pd.DataFrame(job.metrics);m.to_csv(OUT/'conversion.csv',index=False)
    print(m.to_string(index=False))
if __name__=='__main__':main()
