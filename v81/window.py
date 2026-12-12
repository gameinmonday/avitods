"""Separate the age of a price observation from the age of the available history."""
import json
import pandas as pd
from v72.category import baseline,experiment,ROOT,write,np,compare
from v79.price_anchor import corrections,OUT as PREV
from v19.bench import details
OUT=ROOT/'results_v81/window'
NAMES=['last_day','two_days','smooth']
SPEC={'primary':NAMES[0],'controls':NAMES[1:],
 'idea':'V79 gave no clear benefit under simulated loss of the last 1–4 days of history. Use a recent price only while its actual age is below one 24h action horizon. Controls use two days, and an additional 24h half life.',
 'restriction':'Within-query group and observed category count/price/time. Keep all previous item view flags intact. This eligibility requirement uses only the age of a supplied pre-show view. It never uses a day ID. V67 is unchanged if no sufficiently recent comparable viewed item exists.',
 'gate':'Early, D3>=3 folds, D4, late and all raw and shifted positive vs V67. Require positive mixed late under V79 stress vs both V67 and V79 for a test candidate. These are exploratory analyses on previously used days.'}
def changes(q,a):
    edit,_=corrections(q,a)
    old=edit[:,0].copy()
    mask=np.isfinite(a[:,10])&(a[:,8]>0)
    result={}
    for name,h in zip(NAMES,[24.,48.]):
        x=a.copy()
        x[mask&(a[:,10]>=h),10]=np.nan
        result[name]=corrections(q,x)[0][:,0].copy()
        assert np.all((result[name]==0)|(result[name]==old))
    # Assign an age only to rows which had nonzero V79 correction.
    i=np.flatnonzero((old!=0)|mask)
    index=pd.MultiIndex.from_arrays([q[i],a[i,9],a[i,12],a[i,13]])
    codes,values=pd.factorize(index)
    age=np.full(len(values),np.inf)
    src=mask[i];np.minimum.at(age,codes[src],a[i[src],10])
    y=old.copy();y[i]*=np.exp2(-age[codes]/24.)
    result['smooth']=y
    return result,old
def variants(b,a,base,v):
    z,_=baseline(b,a,base,v)
    delta,old=changes(b.d.group,a)
    return dict(v67=z,v79=z+old,**{k:z+x for k,x in delta.items()})
def against(out,names):
    df=pd.read_csv(out/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(PREV/'per_query.csv.gz',usecols=['query_index','recent_budget'],float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(df.v79,ref.loc[df.query_index,'recent_budget'])
    stats={}
    for name in names:
        s=details(df.drop(columns='v15').rename(columns={'v79':'v15',name:'candidate'}))
        stats[name]=json.loads(json.dumps(s).replace('v15','v79'))
        print(name,'vs V79',[round(y['vs_v15']['mean']*1e6) for y in s['days'].values()],s['fold_wins'],*[round(s[k][p]['mean']*1e6) for k in ['all','late','contacts'] for p in ['vs_v15','weighted_vs_v15']])
    write(out/'against_v79.json',stats)
def evaluate(file,spec,fn,out,names):
    experiment(file,spec,fn,out)
    compare(out,names)
    against(out,names)
if __name__=='__main__': evaluate('v81/window.py',SPEC,variants,OUT,NAMES)
