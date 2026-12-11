"""Measure dependence of a fixed freshness tweak on the recorded vs unobserved last category view."""
from v30.fresh import signals
from v28.common import ROOT,array,restore,reference,frame,digest,compare28,write,Boundary
from evaluate import PreparedNDCG,paired_delta
from v19.bench import ratio
import pandas as pd,numpy as np
OUT=ROOT/'results_v30/censor'
SPEC={'scope':'Stress test only. Mask the new freshness adjustment alone. Frozen V27 and other features are not altered. Actual history in test from before day 8, so latest recorded category visit on day 12 is at least 96h old. Train history covers each preceding week.',
      'hidden':'Sites with last visit more recent than cutoff lose observed last. Either disable their boost or substitute the mean recorded gap of comparable test impressions (matched only by test day and binned view count). These are sensitivity scenarios and do not recreate unobserved sessions.',
      'mixture':'Fixed query fraction by unlabeled test day, repeated measures aggregated within query first.',
      'control':'One extra attenuation for a missing interval, exp(-cutoff_hours/24), or switch off after first pseudo day.'}

def test_gaps():
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_test.npy')
    item=np.load(ROOT/'cache/item_test.npy')
    w=np.bincount(day[item==0]-8).astype(float);w/=w.sum()
    edges=[1.5,3.5,7.5,15.5,40.5]
    hist={}
    for k in range(5):
        rows=a[day==k+8]
        bin_=np.searchsorted(edges,rows[:,9])
        hist[k]=[float(np.nanmean(rows[bin_==n,12])) for n in range(len(edges)+1)]
    return w,edges,hist

def main():
    w,bins,hist=test_gaps()
    write(OUT/'choice.json',{**SPEC,'weights':w.tolist(),'gaps':hist,'bins':bins,'sha256':digest(ROOT/'v30/censor.py')})
    ref=reference();parts=[]
    check=pd.read_csv(ROOT/'results_v30/fresh/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    for day in range(5):
        b=Boundary(day,labels=True)
        v27=restore(b)[0]
        a=array(b)
        change=signals(a)['fresh']
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=m.ideal>0
        q=ref[ref.day==day].set_index('query_index').loc[m.group_ids[ok]].reset_index()
        q['v27']=m.per_query(v27)[ok]
        q['fresh']=m.per_query(v27+change)[ok]
        np.testing.assert_allclose(q.fresh,check.loc[q.query_index,'fresh'],rtol=0,atol=2e-15)
        stats={}
        for k in range(5):
            cut=k*24
            hidden=(a[:,12]<cut)
            repl=a.copy()
            repl[hidden,12]=np.asarray(hist[k])[np.searchsorted(bins,a[hidden,9])]
            imp=signals(repl)['fresh']
            for variant,update in [('lost',np.where(hidden,0.,change)),('replace',imp),('damped',imp*np.exp(-k))]:
                v=m.per_query(v27+update)[ok]
                if k==0:np.testing.assert_allclose(q.fresh,v,rtol=0,atol=2e-15)
                stats.setdefault(variant,[]).append(v)
        for name,runs in stats.items():
            q[name]=np.average(np.stack(runs),axis=0,weights=w)
        q['first']=q.v27+w[0]*(q.fresh-q.v27)
        parts.append(q)
        del a,b,repl
    f=pd.concat(parts,ignore_index=True)
    out={}
    for subset,x in [('all',f),('late',f[f.day>=3])]:
        out[subset]={}
        for name in ('fresh','lost','replace','damped','first'):
            val={'raw':paired_delta(x[name],x.v27),'weighted':ratio(x[name]-x.v27,x.pooled_odds.to_numpy().clip(.2,5))}
            out[subset][name]=val
            print(subset,name,round(val['raw']['mean']*1e6),round(val['weighted']['mean']*1e6))
    write(OUT/'report.json',out)
    f.to_csv(OUT/'per_query.csv.gz',index=False)
if __name__=='__main__':main()
