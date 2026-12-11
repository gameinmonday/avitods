"""Robust aggregation rules for 3 tiny forecast heads at the boundary."""
import json
import pandas as pd
from v67.vote import probabilities,SEEDS,OUT as BAG,swap
from v61.age import experiment,ROOT,write,np
from v59.rediscovery import signal
from v19.bench import details
OUT=ROOT/'results_v70/consensus'
SPEC={'primary':'log_pool','motivation':'V67 agreement and averaging outperformed V59, while unanimity did not. Test whether the geometric mean of engagement and contact rates reduces influence from a single overconfident network. No retraining or change in mixture.',
 'controls':'Median of each of the two probabilities. Lower confidence-bound estimate using arithmetic mean minus one standard deviation of forecasts per item, separately for each head. All other exchange rules fixed.',
 'gate':'Positive early, D3 and D4, >=3 parts of D3, raw and V11-weighted final/overall versus V67 mean_cutoff.'}
def heads(b):
    d=b.d
    part='test' if d.name=='test' else 'train'
    return np.stack([probabilities(d)]+[np.load(BAG/f'seed{seed}/{part}.npy',mmap_mode='r')[d.rows] for seed in SEEDS])
def candidates(b,p):
    # q, c are P(engaged) and P(contact), respectively.
    q=p[:,:,1]+p[:,:,2]
    x=np.stack((q,p[:,:,2]),axis=2).astype(float)
    def rank(y):
        a,c=y.T
        c=np.clip(c,0.,a)
        return swap(b,b.v12,[np.column_stack([1-a,a-c,c])],1)
    gm=np.exp(np.mean(np.log(np.maximum(x,1.e-10)),axis=0))
    med=np.median(x,axis=0)
    lower=np.maximum(x.mean(0)-x.std(0),0.)
    return dict(log_pool=rank(gm),median=rank(med),lower=rank(lower))
def variants(b,a,base,v):
    p=heads(b)
    z=v+signal(b,a)['affordable']
    ref=swap(b,b.v12,[p.mean(0)],1)
    updated=candidates(b,p)
    return dict(v67=z+(ref-base),**{k:z+(u-base) for k,u in updated.items()})
def compare(out,names):
    df=pd.read_csv(out/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(BAG/'per_query.csv.gz',usecols=['query_index','mean_cutoff'],float_precision='round_trip').set_index('query_index')
    np.testing.assert_allclose(df.v67,ref.loc[df.query_index,'mean_cutoff'],atol=2e-15,rtol=0)
    stats={}
    for name in names:
        s=details(df.drop(columns='v15').rename(columns={'v67':'v15',name:'candidate'}))
        stats[name]=json.loads(json.dumps(s).replace('v15','v67'))
        print(name,'vs V67',[round(y['vs_v15']['mean']*1e6) for y in s['days'].values()],s['fold_wins'],*[round(s[k][p]['mean']*1e6) for k in ['all','late','contacts'] for p in ['vs_v15','weighted_vs_v15']])
    write(out/'against_v67.json',stats)
if __name__=='__main__':
    experiment('v70/consensus.py',SPEC,variants,OUT)
    compare(OUT,['log_pool','median','lower'])
