"""Attribute V183 expensive to whole duplicate families and audit transfer. No new fitting."""
from math import comb
from types import SimpleNamespace as NS
import json
from v180.context import ROOT,BASE,PreparedNDCG,np,pd,dataset,ordered,digest,OUT as CACHE
from v41.template import signatures
from v183.duplicate import shifts,OUT as STUDY,WORDS

OUT=ROOT/'results_v185'
FLAG=['missing','nonpositive','one','two_to_ten','eleven_to_100','over_100']
DAYS=['0','1','2','3','4','early','late','all']
DELTAS=['open','contact','gain']
# Group-level flags, including the minimum that causes other prices to be demoted.
CHECKS=['all','positive','over_1','over_10','over_100','no_extremes','flat_only','varied_only']
EPS=1.e-14


def raw_part(part):
    raw=[]
    fields=['price','category','day','user_item_views_7d']
    sig=np.load(WORDS/f'signatures_{part}.npy',mmap_mode='r')[:,0]
    if part=='test':fields+=['title']
    at=0
    for chunk in pd.read_csv(ROOT/f'data/{part}.csv.gz',usecols=fields,keep_default_na=False,low_memory=False,chunksize=100000):
        if part=='test':
            codes,t=pd.factorize(chunk.pop('title'),sort=False)
            keys=pd.Series([signatures(word)[0] for word in t],dtype=object)
            values=pd.util.hash_pandas_object(keys,index=False).to_numpy().copy()
            values[keys.to_numpy()=='']=0
            np.testing.assert_array_equal(values[codes],sig[at:at+len(chunk)])
        raw.append(chunk.apply(pd.to_numeric,errors='coerce'))
        at+=len(chunk)
    f=pd.concat(raw,ignore_index=True)
    assert len(f)==len(sig)
    a=np.load(ROOT/f'cache/X_{part}.npy',mmap_mode='r')
    np.testing.assert_array_equal(f.day.to_numpy(),np.load(ROOT/f'cache/day_{part}.npy'))
    np.testing.assert_array_equal(f.category.to_numpy(),a[:,3])
    np.testing.assert_array_equal(f.price.to_numpy(dtype=a.dtype),a[:,1])
    np.testing.assert_array_equal(f.user_item_views_7d.to_numpy()==0,a[:,8]==0)
    print(part,len(f),'raw rows matched',flush=True)
    return f.price.to_numpy(float),sig


def test_data():
    def arr(k):return np.load(ROOT/f'cache/{k}_test.npy',mmap_mode='r')
    g=arr('g')
    starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    b=NS(d=NS(item=arr('item'),group=g,name='test',rows=np.arange(len(g))),
         starts=starts,sizes=np.diff(np.r_[starts,len(g)]))
    old=np.load(ROOT/'results_v171/decision/specific/scores.npy')
    rank=np.load(ROOT/'results_v178/decision/veto/scores.npy')
    return b,arr('X'),ordered(b,old,rank)


def prepare(b,a,s,raw,sign,days):
    n=len(b.starts)
    q=np.repeat(np.arange(n),b.sizes)
    cat=a[b.starts,3].astype(int)
    np.testing.assert_array_equal(cat[q],a[:,3])
    delta=shifts(b,a,sign)['expensive']
    t=pd.DataFrame(dict(q=q,s=sign,p=raw,v=a[:,8],amount=delta))
    t=t[t.s!=0]
    match=t.groupby(['q','s'],sort=False)
    size=match.p.transform('size')
    lo=match.p.transform('min')
    hi=match.p.transform('max')
    eligible=(size>=3)&(t.v==0)
    recomputed=np.zeros(len(a))
    recomputed[t.index]=-.4*(eligible&(lo==hi))-.1*(eligible&(t.p>lo))
    rounded=int(np.count_nonzero(delta!=recomputed))
    # If float32 prices differ, use the actual V183 penalty for the attribution.
    fam=t[size>=3].groupby(['q','s'],sort=False).agg(
        count=('p','size'),priced=('p','count'),low=('p','min'),high=('p','max'),
        penalized=('amount',lambda v:np.count_nonzero(v))).reset_index()
    k=fam.q.to_numpy()
    dq=days[b.starts]
    f=pd.DataFrame(dict(day=dq,category=cat,rows=b.sizes,
        missing=np.add.reduceat(~np.isfinite(raw),b.starts),zero=np.add.reduceat(raw==0,b.starts),
        negative=np.add.reduceat(raw<0,b.starts),one=np.add.reduceat(raw==1,b.starts),
        symbolic=np.add.reduceat((raw>0)&(raw<=10),b.starts),
        active_rows=np.add.reduceat(delta!=0,b.starts),families=np.bincount(k,minlength=n),
        any_triple=np.bincount(k,minlength=n)>0,
        exact_rows=np.add.reduceat(sign!=0,b.starts)))
    fam=fam.loc[fam.penalized>0].reset_index(drop=True)
    k=fam.q.to_numpy()
    fam['day']=dq[k];fam['category']=cat[k]
    lo,hi=fam.low.to_numpy(),fam.high.to_numpy()
    fam['mode']=np.where(lo==hi,'flat','varied')
    fam['flag']=np.select([fam.priced<fam['count'],lo<=0,lo==1,lo<=10,lo<=100],FLAG[:-1],default=FLAG[-1])
    fam['extreme']=(lo<=10)|(fam.priced<fam['count'])|(hi>=1.e8)|(lo*100<hi)
    f['groups']=np.bincount(k,minlength=n)
    f['active']=f.groups>0
    f['many']=f.groups>=2
    for col,key in [('flat','flat'),('varied','varied')]:
        f[col]=np.bincount(k[fam['mode']==key],minlength=n)>0
    for col,mask in [('bad',fam.flag.isin(FLAG[:2])),('tiny',fam.low<=10),('cheap',fam.low<=100),('extreme',fam.extreme)]:
        f[col]=np.bincount(k[mask],minlength=n)>0
    np.testing.assert_array_equal(f.active,f.active_rows>0)
    assert fam.penalized.sum()==f.active_rows.sum()
    def rank(v):return np.lexsort((b.d.item,-v,b.d.group))
    before,after=rank(s),rank(s+delta)
    def in_top(order):
        idx=np.empty_like(order)
        idx[order]=np.arange(len(q))-np.repeat(b.starts,b.sizes)
        return idx<10
    top=np.arange(len(q))-np.repeat(b.starts,b.sizes)<10
    f['rerank']=np.logical_or.reduceat((before!=after)&top,b.starts)
    f['swap']=np.logical_or.reduceat(in_top(before)!=in_top(after),b.starts)
    f['top1']=before[b.starts]!=after[b.starts]
    f['changed_slots']=np.add.reduceat((before!=after)&top,b.starts)
    if b.d.name=='test':
        fam['eligible']=False
        f['eligible']=False
        return f,fam,rounded
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    valid=m.ideal>0
    f['eligible']=valid
    day=int(b.d.name)
    def check(folder,name,v):
        ref=pd.read_csv(folder/'per_query.csv.gz',usecols=['query_index',name],float_precision='round_trip').set_index('query_index')
        np.testing.assert_array_equal(ref.loc[m.group_ids[valid],name],m.per_query(v)[valid])
    check(BASE,'veto',s)
    check(STUDY,'expensive',s+delta)
    f['v178']=m.per_query(s)
    f['v183']=m.per_query(s+delta)
    f['delta']=f.v183-f.v178
    fam['eligible']=valid[k]
    attribute(f,fam,b,s,delta,sign,m)
    return f,fam,rounded


def attribute(f,fam,b,s,delta,sign,m):
    # Exact Shapley allocation within a query. At most eleven interacting families.
    count=len(fam)
    values=np.zeros((count,2));withdraw=np.zeros((count,2))
    impact=np.zeros((len(f),len(CHECKS),2))
    low=fam.low.to_numpy()
    clean=fam.priced.to_numpy()==fam['count'].to_numpy()
    flat=fam['mode'].to_numpy()=='flat'
    allow=np.column_stack([np.ones(count,bool),clean&(low>0),clean&(low>1),clean&(low>10),clean&(low>100),
                          ~fam.extreme.to_numpy(),flat,~flat])
    cache={}
    signs=fam.s.to_numpy()
    for query,ids in fam.groupby('q',sort=False).indices.items():
        if m.ideal[query]<=0:continue
        sl=slice(b.starts[query],b.starts[query]+b.sizes[query])
        k=len(ids)
        if k not in cache:
            assert k<=14
            powers=1<<np.arange(k)
            masks=np.arange(1<<k)
            bits=((masks[:,None]&powers)>0)
            weights=np.zeros((k,len(bits)))
            for j in range(k):
                before=masks[~bits[:,j]]
                w=np.array([1/(k*comb(k-1,int(i).bit_count())) for i in before])
                weights[j,before]=-w
                weights[j,before+powers[j]]=w
            cache[k]=powers,bits,weights
        powers,bits,weights=cache[k]
        adjustments=(sign[sl][None,:]==signs[ids,None])*delta[sl][None,:]
        np.testing.assert_array_equal(adjustments.sum(0),delta[sl])
        scores=s[sl]+bits@adjustments
        lexical=np.argsort(b.d.item[sl])
        top=lexical[np.argsort(-scores[:,lexical],kind='stable',axis=1)[:,:10]]
        y=b.d.y[sl][top]
        discount=m.discount[:y.shape[1]]/m.ideal[query]
        score=np.column_stack(((y==1)@discount,3*((y==3)@discount)))
        rel=score-score[0]
        values[ids]=weights@rel
        withdraw[ids]=rel[-1]-rel[-1-powers]
        impact[query]=rel[powers@allow[ids]]
    for j,name in enumerate(['open','contact']):
        fam[name]=values[:,j]
        f[name]=impact[:,0,j]
        for i,check in enumerate(CHECKS):f[check+'_'+name]=impact[:,i,j]
    fam['gain']=values.sum(1)
    fam['withdraw']=withdraw.sum(1)
    valid=f.eligible
    byquery=np.bincount(fam.q,weights=fam.gain,minlength=len(f))
    np.testing.assert_allclose(byquery[valid],f.delta[valid],rtol=0,atol=1.e-14)
    np.testing.assert_allclose(impact[:,0].sum(1)[valid],f.delta[valid],rtol=0,atol=1.e-14)
    day=int(b.d.name)
    act=pd.read_csv(STUDY/'actions_vs_v178.csv').query("name=='expensive' and day==@day").iloc[0]
    np.testing.assert_allclose(impact[:,0].sum(0),[act.weighted_opens,act.weighted_contacts],rtol=0,atol=5.e-12)


def read_all():
    queries=[];families=[];mismatch={}
    manifest=json.loads((CACHE/'manifest.json').read_text())
    for part in ('train','test'):
        costs,sigs=raw_part(part)
        days=np.load(ROOT/f'cache/day_{part}.npy',mmap_mode='r')
        for day in (range(5) if part=='train' else ['test']):
            if part=='train':
                b,a,_=dataset(day)
                path=CACHE/f'{day}.npy'
                assert digest(path)==manifest[str(day)]
                base=np.load(path)
            else:b,a,base=test_data()
            ix=b.d.rows
            q,g,rounded=prepare(b,a,base,costs[ix],sigs[ix],days[ix])
            mismatch[str(day)]=rounded
            queries.append(q);families.append(g)
            print(day,len(q),q.active.sum(),len(g),rounded,flush=True)
            del b,a,base
    return pd.concat(queries,ignore_index=True),pd.concat(families,ignore_index=True),mismatch


def select(frame,p):
    d=frame.day
    if p=='all':return frame[d<5]
    if p=='early':return frame[d<=2]
    if p=='late':return frame[(d>=3)&(d<=4)]
    if p=='test':return frame[d>=8]
    return frame[d==int(p)]


def concentration(x):
    x=np.asarray(x)
    x=np.sort(x[x>EPS])[::-1]
    if not len(x):return {'n':0}
    shares=x/x.sum()
    return dict(n=len(x),top1=shares[0],top5=shares[:5].sum(),top10=shares[:10].sum(),
                top20=shares[:20].sum(),effective_n=1./(shares@shares))


def describe(q,g):
    cats=[];prices=[];modes=[];checks=[];signature={};freq=[];transfer=[]
    shared_train=set(g[g.day<5].s)
    shared_test=set(g[g.day>=8].s)
    g['other_split']=np.where(g.day<5,g.s.isin(shared_test),g.s.isin(shared_train))
    g['triple_size']=np.select([g['count']==3,g['count']<=5,g['count']<=10],['3','4-5','6-10'],default='11+')
    for p in DAYS+[str(i) for i in range(8,13)]+['test']:
        queries=select(q,p)
        families=select(g,p)
        counts=families.groupby('s').size()
        indicators=['rows','missing','zero','negative','one','symbolic','exact_rows','active_rows',
            'families','any_triple','groups','active','many','flat','varied','bad','tiny','cheap','extreme',
            'rerank','swap','top1','changed_slots']
        freq.append(dict(period=p,queries=len(queries),signatures=len(counts),signature_share_top10=concentration(counts)['top10'],
            repeated_outside_split=int(families.other_split.sum()),**{k:int(queries[k].sum()) for k in indicators},
            **{k+'_rate':queries[k].mean() for k in ['any_triple','active','many','flat','varied','bad','tiny','rerank','swap','top1']}))
        for name in ['mode','flag','other_split','triple_size']:
            for key,sub in families.groupby(name):
                transfer.append(dict(period=p,feature=name,bucket=key,active_families=len(sub),share=len(sub)/len(families),
                    unique_signatures=sub.s.nunique(),penalized=int(sub.penalized.sum()),rows_per_query=sub.penalized.sum()/len(queries)))
        if p not in DAYS:continue
        u=queries[queries.eligible]
        v=families[families.eligible]
        n=len(u)
        all_gain=u.delta.sum()
        for cat,t in u.groupby('category'):
            denom=n-len(t)
            cats.append(dict(period=p,category=cat,queries=len(t),active=int(t.active.sum()),reranked=int(t.rerank.sum()),
                swapped=int(t.swap.sum()),wins=int((t.delta>EPS).sum()),losses=int((t.delta< -EPS).sum()),
                ndcg178=t.v178.mean(),ndcg183=t.v183.mean(),within_delta=t.delta.mean(),
                contribution=t.delta.sum()/n,opens=t.open.sum()/n,contacts=t.contact.sum()/n,
                exclude_category=(all_gain-t.delta.sum())/denom,disable_rule_in_category=(all_gain-t.delta.sum())/n))
        for dims,out in [(['flag','mode'],prices),(['mode'],modes),(['other_split'],modes),(['triple_size'],modes)]:
            for key,sub in v.groupby(dims):
                out.append(dict(period=p,feature='+'.join(dims),bucket='+'.join(map(str,key)),active_families=len(sub),
                    unique_signatures=sub.s.nunique(),open=sub.open.sum()/n,contact=sub.contact.sum()/n,
                    contribution=sub.gain.sum()/n,positive=int((sub.gain>EPS).sum()),negative=int((sub.gain< -EPS).sum())))
        for condition in CHECKS:
            op=u[condition+'_open'];co=u[condition+'_contact']
            checks.append(dict(period=p,condition=condition,n=n,opens=op.mean(),contacts=co.mean(),delta=(op+co).mean(),
                            difference_vs_expensive=(op+co).mean()-all_gain/n,
                            wins=int(((op+co)>EPS).sum()),losses=int(((op+co)< -EPS).sum())))
        by=v.groupby('s').agg(net=('gain','sum'),removed=('withdraw','sum'),count=('gain','size'))
        np.testing.assert_allclose(by.net.sum(),all_gain,atol=1.e-12,rtol=0)
        by['gross']=v.assign(mag=v.gain.abs()).groupby('s').mag.sum()
        signature[p]=dict(eligible_queries=n,active_families=len(v),unique_signatures=len(by),max_occurrences=int(by['count'].max()),
            max_active_groups_per_query=int(u.groups.max()),occurrences=concentration(by['count']),
            positive_net=concentration(by.net),negative_net=concentration(-by.net),
            absolute_net=concentration(abs(by.net)),absolute_contribution=concentration(by.gross),
            positive_mass=by.net.clip(lower=0).sum()/n,negative_mass=by.net.clip(upper=0).sum()/n,
            min_delta_after_single_signature_removal=(all_gain-by.removed.max())/n,
            max_delta_after_single_signature_removal=(all_gain-by.removed.min())/n,
            signatures_reversing_gain=int((by.removed>=all_gain-EPS).sum()))
    tables=dict(categories=cats,prices=prices,modes=modes,sensitivity=checks,frequency=freq,family_mix=transfer)
    for name,rows in tables.items():
        frame=pd.DataFrame(rows)
        if name in ['prices','categories']:
            for p in DAYS:np.testing.assert_allclose(frame.loc[frame.period==p,'contribution'].sum(),
                select(q[q.eligible],p).delta.mean(),atol=1.e-14,rtol=0)
        frame.to_csv(OUT/(name+'.csv'),index=False)
    return signature


def mixture(q):
    tab=[];category=[]
    q['type']=np.select([q.flat&q.varied,q.flat,q.varied],['mixed','flat','varied'],default='none')
    q['size_bin']=np.minimum(3,q.groups)
    test=select(q,'test')
    for period in ['early','late','all']:
        raw=select(q,period)
        for code,t in raw.groupby('category'):
            x=test[test.category==code]
            category.append(dict(period=period,category=code,train_n=len(t),test_n=len(x),
                train_active=t.active.mean(),test_active=x.active.mean(),
                train_rerank=t.rerank.mean(),test_rerank=x.rerank.mean(),train_swap=t.swap.mean(),test_swap=x.swap.mean()))
        for keys in [['category'],['type'],['size_bin'],['category','type'],['category','size_bin']]:
            # Density ratios from all unlabeled query frequencies. Missing cells reported explicitly.
            train_mix=raw.groupby(keys).size().div(len(raw)).rename('train')
            test_mix=test.groupby(keys).size().div(len(test)).rename('test')
            rates=pd.concat([train_mix,test_mix],axis=1).fillna(0.)
            rates['w']=rates.test/rates.train.replace(0,np.nan)
            z=raw[raw.eligible].join(rates.w,on=keys)
            w=z.w.to_numpy()
            assert np.isfinite(w).all()
            tab.append(dict(period=period,features='+'.join(keys),uncovered_test_mass=rates.loc[rates.train==0,'test'].sum(),
                total_variation=.5*(rates.test-rates.train).abs().sum(),eligible=len(z),
                effective_n=w.sum()**2/(w@w),unweighted=z.delta.mean(),weighted=np.average(z.delta,weights=w),
                weighted_opens=np.average(z.open,weights=w),weighted_contacts=np.average(z.contact,weights=w),
                clipped=np.average(z.delta,weights=w.clip(.2,5.))))
    pd.DataFrame(tab).to_csv(OUT/'standardized.csv',index=False)
    pd.DataFrame(category).to_csv(OUT/'category_mix.csv',index=False)


def recurrence(g,q_for_counts):
    """A single D0–2 inventory for all later dates. Never define a feature by test membership."""
    archive=select(g,'early').groupby('s').size()
    rows=[]
    for p in ['3','4','late','test']:
        f=select(g,p).copy()
        hits=f.s.map(archive).fillna(0).astype(int)
        f['prior']=np.select([hits==0,hits<5,hits<20],['new','1-4','5-19'],default='20+')
        for label,sub in f.groupby('prior'):
            ok=sub[sub.eligible]
            props=dict(period=p,prior=label,families=len(sub),unique_signatures=sub.s.nunique(),
                       share=len(sub)/len(f),eligible_families=len(ok))
            if p!='test':
                n=select(q_for_counts,p).eligible.sum()
                props.update(open=ok.open.sum()/n,contact=ok.contact.sum()/n,contribution=ok.gain.sum()/n)
            rows.append(props)
    pd.DataFrame(rows).to_csv(OUT/'recurrence.csv',index=False)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    q,g,rounded=read_all()
    assert int(q.eligible.sum())==31292
    signature=describe(q,g)
    mixture(q)
    recurrence(g,q)
    meta=dict(experiment='V183 expensive versus V178 veto with V180 spacing',train_days=list(range(5)),test_days=list(range(8,13)),
        sources={f:digest(ROOT/f) for f in ['v185/audit.py','v183/duplicate.py','v180/context.py','v41/template.py']},
        raw_vs_float32_penalty_disagreements=rounded,
        raw_test_signatures_reproduced=True,
        method='Exact Shapley split of the full within-query gain among active families, including all subsets. Direct recomputation for individual signature removal and whole price filters. No output contains signatures, titles, search IDs or item IDs.',
        flags=FLAG,extreme='Missing or minimum <=10, maximum >=100M, or max > 100*min within family.',
        signatures=signature)
    (OUT/'report.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('verified all subsets and five days',flush=True)


if __name__=='__main__':main()
