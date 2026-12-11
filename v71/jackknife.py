"""Use previous days' cost of dropping an expert to adjust the relative votes conservatively."""
import pandas as pd
from v70.consensus import experiment,ROOT,write,np,compare,heads,swap,signal
from v8.data import COMPONENTS
from v12.text_margin import predict
from evaluate import blend_scores
OUT=ROOT/'results_v71/jackknife'
SPEC={'primary':'jackknife','history':{'0':[],'1':[],'2':[0],'3':[0,1],'4':[0,1,2],'test':[0,1,2,3,4]},
      'early':'Model contribution estimated on held-out historical predictions by the loss of dropping its score in V68. The V68 control is V59. Use only feedback with one extra intervening date. V67 micro-models and all trained contextual models are frozen. Recompute V3, the 99/1 blend, V12 and V67 cutoff for the perturbed mixture.',
      'rule':'Compute paired cost and standard error per expert; shrink historical point estimates with noise level .0015. Log weight shift by .10 times centered clipped contribution divided by .001. Controls use later-like odds and more damping.',
      'gate':'Require positive D2, D3 (>=3/5), D4, raw and shifted pooled and late vs V67 mean_cutoff.'}
def feedback(days):
    left=pd.read_csv(ROOT/'results_v68/leave_out/per_query.csv.gz',float_precision='round_trip')
    control=pd.read_csv(ROOT/'results_v59/rediscovery/per_query.csv.gz',float_precision='round_trip',usecols=['query_index','affordable'])
    x=left[left.day.isin(days)].merge(control,on='query_index',how='inner',validate='1:1')
    assert len(x)==left.day.isin(days).sum()
    diff=x.affordable.to_numpy()[:,None]-x[['without_'+k for k in COMPONENTS]].to_numpy()
    result=[]
    for weight in (np.ones(len(x)),np.clip(x.pooled_odds.to_numpy(),.2,5.)**.5):
        w=weight/weight.sum()
        point=w@diff
        v=np.sum((w[:,None]*(diff-point))**2,axis=0)
        shrunk=point*(.0015**2/(.0015**2+v))
        result.append(np.clip((shrunk-shrunk.mean())/.001,-1.,1.))
    return result
def variants(b,a,base,v):
    d=b.d;part='test' if d.name=='test' else 'train'
    phrase=np.load(ROOT/f'results_v9/text/phrase_{part}.npy',mmap_mode='r')[d.rows]
    z=v+signal(b,a)['affordable'];p=heads(b)
    tiny=p[0,:,1]+3*p[0,:,2]
    mean=p.mean(0)
    def apply(s):
        anchor=blend_scores(d.group,s,tiny,.01)
        return z+(swap(b,predict(d.group,d.item,anchor,phrase),[mean],1)-base)
    old=apply(d.incumbent)
    output=dict(v67=old,jackknife=old,shifted=old,damped=old)
    past=SPEC['history'][d.name]
    if past:
        raw,tilt=feedback(past)
        write(OUT/f'contribution_{d.name}.json',dict(models=list(COMPONENTS),days=past,raw=raw.tolist(),shifted=tilt.tolist()))
        w=np.column_stack(((1.-d.share[:,None])*d.v2_weights,d.share))
        for name,edit in [('jackknife',.1*raw),('shifted',.1*tilt),('damped',.04*raw)]:
            new=w*np.exp(edit)
            new/=new.sum(1,keepdims=True)
            _,prior=d.reconstruct(new[:,:7]/(1.-new[:,7:]),new[:,7])
            output[name]=apply(prior)
    return output
if __name__=='__main__':
    experiment('v71/jackknife.py',SPEC,variants,OUT)
    compare(OUT,['jackknife','shifted','damped'])
