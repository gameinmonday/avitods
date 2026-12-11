"""Retrospective stress of the V59 affordable add-on with sparse earlier search archives."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG
from v47.posterior import Boundary,frozen
from v58.reach import data,SPEC

OUT=ROOT/'results_v69/rolling'
SEEDS=[69301,69307,69313,69317,69323,69331,69337,69341]
RATE=.31


def schedules(day):
    published=tuple(SPEC['schedule'][str(day)])
    prior=tuple(range(day));old=tuple(range(max(day-1,0)));far=tuple(range(max(day-3,0)));last=prior[-1:]
    return {'v45':((),()),'published_v59':(published,()),'thin_published':((),published),
            'thin_all_previous':((),prior),'all_previous_full':(prior,()),'yesterday_sparse':((),last),
            'old_dense':(old,()),'old_dense_plus_sparse_yesterday':(old,last),
            'far_dense':(far,()),'far_dense_plus_sparse_yesterday':(far,last),
            'published_plus_sparse_yesterday':(published,tuple(i for i in last if i not in published))}


def arr(name):return np.load(ROOT/'cache'/f'{name}.npy',mmap_mode='r')


class Archive:
    def __init__(self):
        h,t=data('train'),data('test')
        self.n=len(h[0]);n=self.n
        self.day=np.r_[h[2],t[2]]
        def encode(k):
            code, labels=pd.factorize(np.r_[h[k],t[k]],sort=False)
            return code.astype('int32'),len(labels)
        self.item, ni=encode(0); self.pair, npair=encode(1);self.nitem=ni;self.npair=npair
        self.parent=np.empty(npair,dtype='int32');self.parent[self.pair]=self.item
        np.testing.assert_array_equal(self.parent[self.pair],self.item)
        del h,t
        self.by_day={d:np.flatnonzero(self.day==d) for d in np.unique(self.day)}
        g=arr('g_train'); nq=int(g.max())+1
        self.full={d:np.unique(self.pair[ix]) for d,ix in self.by_day.items()}
        self.thin={};self.sampling=[]
        for rep,seed in enumerate(SEEDS):
            # One common mask for each complete physical search, across every contrast.
            keep=np.random.default_rng(seed).random(nq)<RATE
            for d in range(5):
                ix=self.by_day[d]; q=g[ix]; retained=keep[q]; distinct=np.unique(q)
                self.thin[rep,d]=np.unique(self.pair[ix[retained]])
                self.sampling.append(dict(day=d,rep=rep,seed=seed,searches=len(distinct),retained=int(keep[distinct].sum()),fraction=float(keep[distinct].mean())))

    def exposure(self,idx,dense,sparse,rep):
        # A listing earns support once per distinct location even with overlapping archive sources.
        seen=np.zeros(self.npair,dtype=bool)
        for d in dense: seen[self.full[d]]=True
        for d in sparse: seen[self.thin[rep,d]]=True
        n=np.bincount(self.parent[seen],minlength=self.nitem)[self.item[idx]]
        local=seen[self.pair[idx]]
        return n,n-local


def factor(count,out):
    return (count>0)/np.sqrt(1+np.maximum(out.astype(float)-3.,0.))


def archive_reference():
    key=['day','query_index']; paths=[('results_v45/catalog',['fold','catalog','pooled_odds']),('results_v59/rediscovery',['affordable'])]
    a,b=[pd.read_csv(ROOT/p/'per_query.csv.gz',usecols=key+fields,float_precision='round_trip') for p,fields in paths]
    c=pd.read_csv(ROOT/'results_v21/audit/clusters.csv.gz',usecols=key+['component'])
    return a.merge(b,on=key,validate='one_to_one').merge(c,on=key,validate='one_to_one').set_index('query_index',verify_integrity=True)


def rank_day(db,ref,day):
    b=Boundary(day,labels=True); a,_,_,v45=frozen(b)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y); eligible=m.ideal>0
    src=b.d.rows;assert (db.day[src]==day).all()
    weights=.085*np.interp(a[:,23],[0,.2,.5,.75,1],[1.42,1.38,1.,.38,.4])*(a[:,8]==0)
    qs=m.group_ids[eligible]; meta=ref.loc[qs].reset_index().copy();assert (meta.day==day).all()
    def score(added):return m.per_query(v45+added)[eligible]
    anchor=score(0.); np.testing.assert_allclose(anchor,meta.catalog,rtol=0,atol=2e-15)
    scenarios=schedules(day);rows={k:[] for k in scenarios}; controls={ ((),()):anchor }; reps=[]
    for rep in range(len(SEEDS)):
        cache=controls.copy()
        for name,(dense,sparse) in scenarios.items():
            sparse=tuple(j for j in sparse if j not in dense)
            k=(dense,sparse)
            if k not in cache:
                count,out=db.exposure(src,dense,sparse,rep)
                cache[k]=score(weights*factor(count,out))
                if not sparse:controls[k]=cache[k]
            result=cache[k]; rows[name].append(result)
        for name in scenarios:
            v=rows[name][-1]; reps.append(dict(day=day,rep=rep,scenario=name,n=len(v),ndcg=float(v.mean()),delta_to_v45=float((v-anchor).mean())))
    for name,items in rows.items():meta[name]=np.mean(items,axis=0) if scenarios[name][1] else items[0]
    np.testing.assert_allclose(meta.published_v59,meta.affordable,rtol=0,atol=2e-15)
    assert np.array_equal(meta.v45,anchor)
    print('day',day,'scored',len(meta),'masks',len(SEEDS),flush=True)
    return meta,reps


def interval(x,w,codes):
    mu=float(np.average(x,weights=w));n=len(x);delta=w*(x-mu)
    err=1.96*np.sqrt(n/(n-1)*np.dot(delta,delta))/w.sum()
    cl=pd.factorize(codes,sort=False)[0];s=np.bincount(cl,weights=delta);C=len(s)
    ce=t.ppf(.975,C-1)*np.sqrt(C/(C-1)*np.dot(s,s))/w.sum()
    return [mu,mu-err,mu+err,mu-ce,mu+ce]


def summarize(frame):
    scenarios=list(schedules(4)); compar=[(s,b) for s in scenarios for b in ('v45','published_v59') if s!=b]
    compar+= [('far_dense_plus_sparse_yesterday','far_dense'),('old_dense_plus_sparse_yesterday','old_dense'),('published_plus_sparse_yesterday','published_v59'),('thin_all_previous','thin_published')]
    samples={**{f'day{d}':q for d,q in frame.groupby('day')},'all':frame,'days1_4':frame[frame.day>0],
             'late':frame[frame.day>=3],**{f'day3_fold{f}':q for f,q in frame[frame.day==3].groupby('fold')},
             **{f'day0_half{f}':q for f,q in frame[frame.day==0].groupby('fold')}}
    output=[]
    for period,q in samples.items():
        w=q.pooled_odds.clip(.2,5.).to_numpy();clusters=pd.MultiIndex.from_frame(q[['day','component']]);ones=np.ones(len(q))
        for model,base in dict.fromkeys(compar):
            delta=q[model].to_numpy()-q[base].to_numpy()
            mean,lo,hi,clo,chi=interval(delta,ones,clusters);we,wl,wh,wcl,wch=interval(delta,w,clusters)
            output.append(dict(period=period,scenario=model,reference=base,n=len(q),ndcg=float(q[model].mean()),reference_ndcg=float(q[base].mean()),delta=mean,low95=lo,high95=hi,cluster_low95=clo,cluster_high95=chi,weighted_delta=we,weighted_low95=wl,weighted_high95=wh,weighted_cluster_low95=wcl,weighted_cluster_high95=wch,up=int((delta>1e-14).sum()),down=int((delta< -1e-14).sum())))
    return pd.DataFrame(output)


def test_support(db):
    a=arr('X_test');allrows=[]
    for day in range(8,13):
        ix=db.by_day[day];unseen=a[ix-db.n,8]==0
        n,r=db.exposure(ix,tuple(range(5)),(),0);base=factor(n,r)*unseen
        n2,r2=db.exposure(ix,tuple(range(5))+tuple(range(8,day)),(),0);new=factor(n2,r2)*unseen
        allrows.append(dict(day=day,rows=len(ix),existing_bonus_rows=int((base>0).sum()),rolling_bonus_rows=int((new>0).sum()),newly_supported=int(((new>0)&(base==0)).sum()),bonus_attenuated=int((new<base).sum()),
                            bonus_strengthened=int((new>base).sum())))
    return allrows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    design=dict(seeds=SEEDS,retention=RATE,calendar={str(d):schedules(d) for d in range(5)},
        interpretation='Only archive support in the V59 affordable bonus changes. The entire V45 base (including its own archived components), current seen flag, prices and test-like odds are frozen. Never reads future days. Evaluation dates cannot reproduce the real temporal gap or competition labels. Real observed earlier test days are already sparse and are not thinned again in the coverage-only calculation.',
        inference='Keep or drop an entire search. Pair every scenario on the same mask. Average NDCG over masks per eligible query first; one query contributes one observation. Report query-paired and day/component-clustered 95% CIs, plus frozen V11 weights. Same-day source and target are disjoint. No parameter choices from this study.')
    (OUT/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    db=Archive();pd.DataFrame(db.sampling).to_csv(OUT/'sampling.csv',index=False)
    ref=archive_reference();frames=[]; reps=[]
    for day in range(5):
        q,sub=rank_day(db,ref,day);frames.append(q);reps.extend(sub);gc.collect()
    pooled=pd.concat(frames,ignore_index=True); assert len(pooled)==len(ref)==31292 and pooled.query_index.is_unique
    pooled.to_csv(OUT/'per_query.csv.gz',index=False,float_format='%.17g')
    pd.DataFrame(reps).to_csv(OUT/'mask_means.csv',index=False,float_format='%.17g')
    summary=summarize(pooled);summary.to_csv(OUT/'summary.csv',index=False,float_format='%.17g')
    pd.DataFrame(test_support(db)).to_csv(OUT/'test_coverage.csv',index=False)
    print(summary[(summary.period=='day4')&(summary.scenario.isin(['far_dense','far_dense_plus_sparse_yesterday','published_plus_sparse_yesterday','thin_published']))][['scenario','reference','delta','low95','high95']].to_string(index=False),flush=True)


if __name__=='__main__':main()
