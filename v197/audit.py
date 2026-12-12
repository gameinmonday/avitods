"""Decompose V187 into adjacent swaps, comparing the exact same day under two score vectors."""
from v186.context import current,ROOT,np,pd,write,digest,PreparedNDCG,dataset,ci,original
from v187.permuted import changes
from v197.cache import codes
from v197.check import gapbase
from scipy.stats import spearmanr
OUT=ROOT/'results_v197/audit'
COL={'reordered':1,'measure':2,'stems':3}
def rank(b,s):return np.lexsort((b.d.item,-s,b.d.group))

def swaps(b,a,x,m,base,key,effect):
    # Stable merge of the marked and unmarked lists. Insertion proceeds left-to-right
    # through the new order. At each step pass one challenger upward over the rows
    # it displaced. No row crosses another having the same binary penalty.
    y=b.d.y.astype(int)
    ix=rank(b,base)
    dest=rank(b,base+effect)
    w=np.r_[m.discount,0.]
    active=(m.ideal>0)&np.logical_or.reduceat(ix!=dest,b.starts)
    data=[]
    for q in np.flatnonzero(active):
        l=b.starts[q];h=l+b.sizes[q]
        old=ix[l:h].tolist()
        proposal=dest[l:h].tolist()
        for i,row in enumerate(proposal[:10]):
            j=old.index(row)
            if j==i:continue
            assert j>i and effect[row]==0
            old.pop(j)
            for k in range(min(j,10),i,-1):
                down=old[k-1]
                assert effect[down]==-.1
                discount=(w[k-1]-w[k])/m.ideal[q]
                action=(y[row]-y[down])*discount
                con=((y[row]==3)*3-(y[down]==3)*3)*discount
                relationship=x[down,COL[key]]==x[row,COL[key]]
                gap=base[down]-base[row]
                assert 0<=gap<=.10000001
                data.append((q,int(a[row,3]),row,down,k,action,con,gap,
                             relationship,a[row,1]<a[down,1],a[row,0]>=a[down,0],a[row,8]>0,
                             float(a[row,0]),float(a[down,0])))
            old.insert(i,row)
        assert old[:10]==proposal[:10]
    df=pd.DataFrame(data,columns=['q','category','row','donor','rank','gain','contact','score_gap','same','cheaper','pctr','seen','p_up','p_down'])
    df['band']=np.select([df['rank']==1,df['rank']<=3,df['rank']==10],['first','2-3','cutoff'],default='4-9')
    assert not df.duplicated(['row','donor']).any()
    delta=m.per_query(base+effect)-m.per_query(base)
    check=df.groupby('q').gain.sum().reindex(np.arange(len(delta)),fill_value=0.).to_numpy()
    np.testing.assert_allclose(check,np.nan_to_num(delta),atol=5.e-16,rtol=0.)
    return df,delta

def group_stats(day,key,f,n,attr,tag):
    a=f.gain.to_numpy()
    q=f.groupby('q').gain.sum()
    return dict(day=day,model=key,feature=attr,level=str(tag),eligible_queries=n,
        queries=len(q),swaps=len(f),contributing_pairs=np.count_nonzero(a),
        winning_pairs=int((a>0).sum()),losing_pairs=int((a<0).sum()),
        delta=a.sum()/n,contacts=f.contact.sum()/n,opens=(f.gain.sum()-f.contact.sum())/n,
        positive=a[a>0].sum()/n,negative=a[a<0].sum()/n,median_score_gap=f.score_gap.median(),
        max_query_gain=q.max()/n,min_query_gain=q.min()/n)
def one(day):
    b,a,z=dataset(day)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    n=int(ok.sum())
    base=current(b,a,z)[0]
    x=codes()[b.d.rows]
    ref=pd.read_csv(ROOT/'results_v187/units/per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[m.group_ids[ok]]
    regular={};stats=[];profiles=[];overlap=[]
    cluster=original().set_index('query_index').loc[m.group_ids[ok],'component'].to_numpy()
    err={}
    setups={str(day):base}
    if day==4:
        setups['gap']=gapbase(b,a)
        cold=pd.read_csv(ROOT/'results_v187/gap/full.csv').set_index('model')
    change=changes(b,a,x)
    for scenario,s in setups.items():
        for key,d in change.items():
            f,delta=swaps(b,a,x,m,s,key,d)
            if scenario!='gap':
                np.testing.assert_array_equal(m.per_query(s+d)[ok],ref[key])
                if day==4:
                    regular[key]=f
                    err[key]=delta[ok]
            else:
                np.testing.assert_allclose(delta[ok].mean(),cold.loc[key,'delta'],atol=1.e-14)
                reg=regular[key]
                join=f.merge(reg,on=['row','donor'],how='outer',suffixes=['_gap','_full'],indicator=True)
                cohort=np.where(join._merge=='left_only','cold_only',np.where(join._merge=='right_only','regular_only',
                            np.where(join.rank_gap==join.rank_full,'shared_same_rank','shared_other_rank')))
                for attr,v in [('all',np.full(len(join),'all')),('pair',cohort),('pair_rank',np.char.add(np.char.add(cohort,':'),np.where(join.band_full.fillna('-').eq(join.band_gap.fillna('-')),join.band_gap.fillna('-'),join.band_full.fillna('-')+'→'+join.band_gap.fillna('-')).astype(str)))]:
                    for part,t in join.groupby(v):
                        gap=t.gain_gap.fillna(0);full=t.gain_full.fillna(0)
                        overlap.append(dict(model=key,feature=attr,part=part,swaps=len(t),contributing=np.count_nonzero((gap!=0)|(full!=0)),
                            regular=full.sum()/n,cold=gap.sum()/n,shift=(gap-full).sum()/n))
                u=err[key];v=delta[ok];dif=v-u
                c=ci(dif,np.ones(n),cluster)
                hit=(np.abs(v)>1e-14)|(np.abs(u)>1e-14)
                agg=pd.Series(dif).groupby(cluster).sum().sort_values()
                k=int(np.searchsorted(np.cumsum(-agg.values[:int((agg<0).sum())]),-dif.sum(),'left')+1)
                profiles.append(dict(model=key,n=n,groups=c['clusters'],regular=u.mean(),cold=v.mean(),difference=dif.mean(),
                    low95=c['ci95'][0],high95=c['ci95'][1],positive_regular=int((u>1e-14).sum()),negative_regular=int((u< -1e-14).sum()),
                    positive_cold=int((v>1e-14).sum()),negative_cold=int((v< -1e-14).sum()),
                    scoring_either=int(hit.sum()),scoring_both=int(((np.abs(v)>1e-14)&(np.abs(u)>1e-14)).sum()),
                    gain_correlation_either=np.corrcoef(u[hit],v[hit])[0,1],changed_sign=int(((u*v)< -1e-24).sum()),
                    worst_component=agg.iloc[0]/n,best_component=agg.iloc[-1]/n,worst_components_for_difference=k))
            stats.append(group_stats(scenario,key,f,n,'all','all'))
            for field in ['band','same','cheaper','pctr','seen','category','rank']:
                for tag,sub in f.groupby(field):
                    stats.append(group_stats(scenario,key,sub,n,field,tag))
    return stats,profiles,overlap
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    stats=[];profiles=[];overlap=[]
    for d in range(5):
        a,b,c=one(d);stats.extend(a);profiles.extend(b);overlap.extend(c)
        print(d,len(a),flush=True)
    table=pd.DataFrame(stats);table.to_csv(OUT/'swaps.csv',index=False)
    profiles=pd.DataFrame(profiles);profiles.to_csv(OUT/'paired.csv',index=False)
    pd.DataFrame(overlap).to_csv(OUT/'overlap.csv',index=False)
    print(profiles.to_string(index=False))
    h=table.query("model=='reordered' and feature=='band'")
    print(h.pivot(index='day',columns='level',values='delta').mul(1e6).round(2).to_string())
    print(h.pivot(index='day',columns='level',values='contributing_pairs').to_string())
if __name__=='__main__':main()
