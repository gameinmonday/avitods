"""Retain or cancel the V81 change per search using predicted discounted contact probabilities."""
from v72.category import baseline,experiment,ROOT,write,np,compare
from v81.window import OUT as V81,changes,pd,details,json
OUT=ROOT/'results_v82/protect'
NAMES=['veto','consent','gain']
SPEC={'primary':'veto','anchor':'V81 two_days',
 'idea':'The 48h pricing rule is stronger than V67 overall but slightly weaker on slates with contacts. Compare the same 3 out-of-fold networks before and after V81. Cancel the edit for a search only if all three predict a reduction of the sum of P(contact) discounted in the top ten.',
 'controls':'Veto by two networks, veto by all three using expected target instead of contact. Check both full and contact subsets. No threshold fit and no extra retrospective information.',
 'gate':'Require positive early, D3 (3/5 parts), D4, all, late, both weighted and unweighted vs V81. Require positive aggregate contact subset vs V81. Require stress test before release.'}
def guard(b,z,w,p):
    touched=np.logical_or.reduceat(w!=z,b.starts)
    idx=np.flatnonzero(np.repeat(touched,b.sizes))
    if not len(idx):return {k:w for k in NAMES}
    q=b.d.group[idx];item=b.d.item[idx];n=b.sizes[touched]
    offsets=np.cumsum(n)-n
    ranks=np.arange(len(idx))-np.repeat(offsets,n)
    disc=(ranks<10)/np.log2(ranks+2.)
    def dcg(x):
        ii=idx[np.lexsort((item,-x[idx],q))]
        y=p[:,ii,1:].astype(np.float64)
        return np.add.reduceat(y*disc[None,:,None],offsets,axis=1)
    change=dcg(w)-dcg(z)
    contacts=(change[:,:,1]<-1.e-14).sum(0)
    gain=(change[:,:,0]+3*change[:,:,1]<-1.e-14).sum(0)
    out={}
    for k,cancel in zip(NAMES,[contacts==3,contacts>=2,gain==3]):
        mask=np.zeros(len(b.starts),bool);mask[touched]=cancel
        out[k]=np.where(np.repeat(mask,b.sizes),z,w)
    return out
def variants(b,a,base,v):
    z,p=baseline(b,a,base,v)
    w=z+changes(b.d.group,a)[0]['two_days']
    return dict(v67=z,v81=w,**guard(b,z,w,p))
def against(out,names):
    x=pd.read_csv(out/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(V81/'per_query.csv.gz',usecols=['query_index','two_days'],float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(x.v81,ref.loc[x.query_index,'two_days'])
    stats={}
    for k in names:
        s=details(x.drop(columns='v15').rename(columns={'v81':'v15',k:'candidate'}))
        stats[k]=json.loads(json.dumps(s).replace('v15','v81'))
        print(k,'vs V81',[round(y['vs_v15']['mean']*1e6) for y in s['days'].values()],s['fold_wins'],*[round(s[p][col]['mean']*1e6) for p in ['all','late','contacts'] for col in ['vs_v15','weighted_vs_v15']])
    write(out/'against_v81.json',stats)
def evaluate(file,spec,fn,out,names):
    experiment(file,spec,fn,out)
    compare(out,names)
    against(out,names)
if __name__=='__main__':evaluate('v82/protect.py',SPEC,variants,OUT,NAMES)
