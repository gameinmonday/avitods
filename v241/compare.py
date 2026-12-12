"""Rebase full and censored paired V225 comparisons to the locked V240 ranking."""
from v233.base import ROOT,ci,original,np,pd,trial,paired,cold,current
from v240.order import direct
ANCHOR=ROOT/'results_v240/order'

def compare(folder,names):
    assert names[0]=='demand'
    t=pd.read_csv(folder/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    r=pd.read_csv(ANCHOR/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[t.index]
    np.testing.assert_array_equal(t.demand,r.demand)
    assert t.index.is_unique and len(t)==31292
    t['component']=original().set_index('query_index').loc[t.index,'component']
    x=pd.read_csv(folder/'gap_query.csv.gz',float_precision='round_trip').set_index('query_index')
    g=pd.read_csv(ANCHOR/'gap_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[x.index]
    np.testing.assert_array_equal(x.demand,g.demand)
    assert (t.loc[x.index,'day']==4).all()
    for c in ['component','day','pooled_odds']:x[c]=t.loc[x.index,c]
    actions=pd.read_csv(folder/'direct_vs_v225.csv').set_index(['model','period'])
    a=pd.read_csv(folder/'gap.csv').set_index('model')
    rows=[]
    for tag,f in [*t.groupby('day'),('all',t),('early',t[t.day<3]),('late',t[t.day>=3]),
                   ('contacts',t[t.n_contacts>0]),*[(f'd3_{j}',f) for j,f in t[t.day==3].groupby('fold')],
                   ('gap',x)]:
        cluster=pd.MultiIndex.from_frame(f[['day','component']])
        for name in names[1:]:
            delta=(f[name]-f.demand).to_numpy()
            c=ci(delta,np.ones(len(f)),cluster)
            row=dict(period=str(tag),model=name,n=len(f),ndcg=f[name].mean(),v240=f.demand.mean(),
                     delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],
                     weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),
                     wins=(delta>1.e-14).sum(),losses=(delta< -1.e-14).sum())
            if tag=='gap' or (name,str(tag)) in actions.index:
                af=a if tag=='gap' else actions.xs(str(tag),level='period')
                for k in ['open_delta','contact_delta','open_slots','contact_slots']:
                    row[k]=af.loc[name,k]-af.loc['demand',k]
                assert row['open_slots']==row['contact_slots']==0
                assert abs(row['open_delta']+row['contact_delta']-row['delta'])<1.e-13
            rows.append(row)
    result=pd.DataFrame(rows)
    result.to_csv(folder/'vs_v240.csv',index=False)
    print('Compared to V240, x 1e6',flush=True)
    for k in names[1:]:
        sub=result[result.model==k].set_index('period')
        d3=(sub.loc[[f'd3_{i}' for i in range(5)],'delta']>1.e-14).sum()
        print(k,'positive D3 parts',d3,flush=True)
        print((sub.loc[['0','1','2','3','4','all','early','late','gap'],
                    ['delta','weighted_delta','contact_delta','low95','high95']]*1.e6).round(2).to_string(),flush=True)
    return result

def run(path,spec,folder,fn,names):
    trial(path,spec,folder,lambda b,a,z:fn(b,a,current(b,a,z)),names)
    paired(folder,names)
    direct(folder,names)
    cold(folder,lambda b,a,s:fn(b,a,s,True))
    return compare(folder,names)

def masked(folder,names,factory):
    from v233.masked import sample,report
    dest=folder.parent/'checks'
    dest.mkdir(exist_ok=True,parents=True)
    refs={}
    frames={}
    for key in ['gap','d3','d4']:
        refs[key],frames[key]=sample(key,factory,folder,names)
        print('evaluated',key,flush=True)
    for key in ['gap','d3','d4','late']:
        window=[key] if key!='late' else ['d3','d4']
        base=pd.read_csv(ANCHOR.parent/f'checks/{key}_masks.csv')
        base=base[base.model=='demand'].sort_values('rep')
        for anchor in ['v225','v240']:
            if anchor=='v225':
                m=refs
                compare=names
            else:
                m={k:dict(f,v183=f['demand']) for k,f in refs.items()}
                compare=names[1:]
            sums,rep=report(m,frames,compare,window)
            t=pd.DataFrame(sums).rename(columns={'v183':anchor})
            r=pd.DataFrame(rep).rename(columns={'v183':anchor})
            values=r[r.model==compare[0]].sort_values('rep')
            np.testing.assert_allclose(values['ndcg' if anchor=='v225' else anchor],base.ndcg,atol=2.e-15,rtol=0.)
            t.to_csv(dest/f'{key}_vs_{anchor}.csv',index=False)
            r.to_csv(dest/f'{key}_masks_vs_{anchor}.csv',index=False)
            if anchor=='v240':
                print(key,'vs V240')
                print(t[t.scenario=='test_mix'][['model','ndcg','delta','contact_delta']].round(7).to_string(index=False),
                    r.assign(win=r.delta>0).groupby('model').win.sum().to_dict(),flush=True)
