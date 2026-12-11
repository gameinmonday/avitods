"""Stress-test masking whole past searches independently of the current list and targets."""
import numpy as np
import pandas as pd
from evaluate import PreparedNDCG
from v19.bench import reference,summary,write,ROOT,array
from v20.recent import keys,previous,correction
from v21.fatigue import additions
from v15.metric_boundary import Boundary

OUT=ROOT/'results_v21/thinning'
SPEC={'history_rates':[.32,.60,1.],'seeds':12,'seed':20261212,'days':[3,4],
      'diagnostic':'All current queries retained. Randomly thin only prior searches. Preserve complete previous slates, ties and the original age clock, no labels in input. Estimate query intervals after averaging across masks. Search sampling scheme in the competition is unknown.'}

class Clock:
    def __init__(self,b,a):
        self.b,self.a=b,a
        part='test' if b.d.name=='test' else 'train'
        day=np.load(ROOT/f'cache/day_{part}.npy',mmap_mode='r')[b.d.rows]
        id_=keys(part)[b.d.rows]
        self.age=a[:,2].astype(float)
        self.idx=idx=np.lexsort((self.age,id_,day))
        self.start=np.r_[True,(day[idx[1:]]!=day[idx[:-1]])|(id_[idx[1:]]!=id_[idx[:-1]])]
        self.bucket=np.maximum.accumulate(np.where(self.start | np.r_[True,np.diff(self.age[idx])!=0],np.arange(len(idx)),0))
        self.begin=np.maximum.accumulate(np.where(self.start,np.arange(len(idx)),0))
        self.group=np.repeat(np.arange(len(b.starts)),b.sizes)[idx]
    def features(self,mask):
        b,a,idx=self.b,self.a,self.idx
        last=np.maximum.accumulate(np.where(mask[self.group],np.arange(len(idx)),-1))
        earlier=last[self.bucket-1]
        prev=np.empty_like(idx);prev[idx]=idx[earlier]
        valid=np.empty(len(idx),bool)
        valid[idx]=earlier>=self.begin
        gap=(self.age-self.age[prev])*86400
        valid&=(gap>0)&(gap<3600)&(a[:,7]==a[prev,7])
        p=correction(b,a,prev,valid,gap)
        return {'flat':-.38*valid,'recent':p,'selective':additions(a,prev,valid,p)[2]},valid

def run():
    write(OUT/'design.json',SPEC)
    ref=reference()
    test=Boundary('test')
    original,valid=Clock(test,array(test)).features(np.ones(len(test.starts),bool))
    test_coverage=dict(any_repeat=float(np.logical_or.reduceat(valid,test.starts).mean()),
                       partial_repeat=float(np.logical_or.reduceat(original['recent']!=0,test.starts).mean()),
                       rows_with_any_repeat=float(valid.mean()))
    print('test',test_coverage,flush=True)
    del test
    out=[]
    for day in SPEC['days']:
        b=Boundary(day,labels=True)
        a=array(b);clock=Clock(b,a)
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=m.ideal>0
        base=b.predict(.25)[0]
        names=['flat','recent','selective']
        q=ref[ref.day==day].set_index('query_index').loc[m.group_ids[ok]].reset_index()
        for rate in SPEC['history_rates']:
            means={k:[] for k in names}
            cover=[]
            for rep in range(SPEC['seeds'] if rate<1 else 1):
                mask=np.random.default_rng(SPEC['seed']+day*113+rep).random(len(b.starts))<rate
                delta,valid=clock.features(mask)
                if rate==1:
                    prev,check,dt=previous(b,a)
                    np.testing.assert_array_equal(valid,check)
                    np.testing.assert_array_equal(delta['recent'],correction(b,a,prev,check,dt))
                    np.testing.assert_array_equal(delta['selective'],additions(a,prev,check,delta['recent'])[2])
                cover.append([np.logical_or.reduceat(valid,b.starts).mean(),np.logical_or.reduceat(delta['recent']!=0,b.starts).mean(),valid.mean()])
                for name in names:
                    means[name].append(m.per_query(base+delta[name])[ok])
            cov=np.mean(cover,axis=0)
            print(day,rate,cov.round(4),flush=True)
            out.append(q.assign(**{k:np.mean(v,axis=0) for k,v in means.items()},rate=rate,repeat=cov[0],partial=cov[1],rows_repeat=cov[2]))
    full=pd.concat(out,ignore_index=True)
    result={'test':test_coverage,'validation':{}}
    for rate,part in full.groupby('rate'):
        cov=part[['repeat','partial','rows_repeat']].mean().to_dict()
        score={k:summary(part.rename(columns={k:'candidate'})) for k in means}
        print(rate,cov,[(k,round(v['vs_v15']['mean'],7),round(v['weighted_vs_v15']['mean'],7)) for k,v in score.items()])
        result['validation'][str(rate)]={'coverage_eligible_day_weighted':cov,'scores':score}
    write(OUT/'report.json',result)
    full.to_csv(OUT/'per_query.csv.gz',index=False)
if __name__=='__main__': run()
