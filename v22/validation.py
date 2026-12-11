"""Re-evaluate V22 versus V21 and V15 after uniformly thinning whole prior searches."""
import numpy as np
import pandas as pd
from evaluate import PreparedNDCG
from v19.bench import reference,summary,write,ROOT,array
from v19.offer import components
from v21.thinning import SPEC,Clock,Boundary

OUT=ROOT/'results_v22/validation'
def run():
    ref=reference()
    check=pd.read_csv(ROOT/'results_v22/auction/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    full=[]
    for day in SPEC['days']:
        b=Boundary(day,labels=True)
        a=array(b);clock=Clock(b,a)
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=m.ideal>0
        base=b.predict(.25)[0]
        parts=components(a,array(b,'offer_shape','v2/cache'))
        q=ref[ref.day==day].set_index('query_index').loc[m.group_ids[ok]].reset_index()
        for rate in [0.,.32,.42,.6,1.]:
            replicas=[];cov=[]
            for rep in range(SPEC['seeds'] if rate not in [0.,1.] else 1):
                mask=np.random.default_rng(SPEC['seed']+day*113+rep).random(len(b.starts))<rate
                delta,valid=clock.features(mask)
                v21=base+delta['selective']
                v22=v21+parts['bulk']+parts['revisit']
                cov.append(valid.mean())
                scores=np.column_stack([m.per_query(s)[ok] for s in [v21,v22]])
                if rate==1:
                    np.testing.assert_allclose(scores,check.loc[q.query_index,['selective','supply']],atol=2e-15,rtol=0.)
                replicas.append(scores)
            ab=np.mean(replicas,axis=0)
            full.append(q.assign(v21=ab[:,0],candidate=ab[:,1],rate=rate,repeat=np.mean(cov)))
            print(day,rate,np.mean(cov),np.mean(ab[:,1]-ab[:,0]),flush=True)
    full=pd.concat(full,ignore_index=True)
    out={}
    for rate,p in full.groupby('rate'):
        score=summary(p)
        actual=summary(p.drop(columns='v15').rename(columns={'v21':'v15'}))
        result=dict(repeat=float(p['repeat'].mean()),candidate=score['candidate'],
                    vs_v15=score['vs_v15'],vs_v21=actual['vs_v15'],vs_99_1=score['vs_blend99'],
                    weighted_vs_v15=score['weighted_vs_v15'],weighted_vs_v21=actual['weighted_vs_v15'])
        print(rate,*[round(result[k]['mean'],7) for k in ['vs_v15','vs_v21','weighted_vs_v15','weighted_vs_v21']])
        out[str(rate)]=result
    write(OUT/'report.json',dict(design='Fixed D3-4 thinning, 12 masks per date for interior shares. Closest to 6.31 percent test repeats expected around retention .42.',scores=out))
    full.to_csv(OUT/'per_query.csv.gz',index=False)
if __name__=='__main__':run()
