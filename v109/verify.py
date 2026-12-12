"""Paired factorial breakdown with the normalized action head, with or without the new signals."""
from v109.train import ROOT,OUT,write,np
from v107.verify import forecasts
from v108.train import OUT as INPUTS
from v85.verify import forecasts as original
from v19.bench import frame,reference,details,Boundary
from v105.history import anchor,run
from v67.vote import swap
from v70.consensus import heads
from evaluate import blend_scores
from v12.text_margin import predict
import pandas as pd
INDIVIDUAL=ROOT/'results_v109/individual'
NAMES=['paired','veto','blend']
SPEC={'primary':'paired','plan':'Same interventions and V102 gate as V107-8. V109 uses both changes. The paired control is V85. Also report all four standalone networks and the four-way mean before touching V102.',
      'hypothesis':'Adaptive query-wise normalization may be more effective with behavior and activation features visible in hidden vectors.'}
def utility(b):
    return dict(tiny85=original(b).astype(float).prod(1),tiny107=forecasts(b).astype(float).prod(1),
                tiny108=forecasts(b,INPUTS).astype(float).prod(1),tiny109=forecasts(b,OUT).astype(float).prod(1))
def individual():
    ref=reference();scores=[]
    for day in range(5):
        b=Boundary(day,labels=True)
        p=utility(b)
        mean=np.mean(list(p.values()),axis=0)
        f=frame(b,dict(**p,mean_four=mean),ref)
        scores.append(f)
        print(day,[round(f[k].mean(),7) for k in [*p,'mean_four']],flush=True)
    df=pd.concat(scores,ignore_index=True)
    for i in (107,108):
        k=f'tiny{i}'
        old=pd.read_csv(ROOT/f'results_v{i}/individual/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
        for n in ('tiny85',k):
            np.testing.assert_array_equal(old.loc[df.query_index,n],df[n])
    assert len(df)==31292
    INDIVIDUAL.mkdir(exist_ok=True,parents=True)
    for k in ('tiny109','mean_four'):write(INDIVIDUAL/f'{k}.json',details(df.rename(columns={k:'candidate'})))
    df.to_csv(INDIVIDUAL/'per_query.csv.gz',index=False,float_format='%.17g')
    df['signal_main']=.5*(df.tiny108+df.tiny109-df.tiny85-df.tiny107)
    df['slate_main']=.5*(df.tiny107+df.tiny109-df.tiny85-df.tiny108)
    df['interaction']=df.tiny109-df.tiny108-df.tiny107+df.tiny85
    from v27.uncertainty import ci
    from v79.stress import original as previous
    clusters=previous().set_index('query_index')
    np.testing.assert_array_equal(clusters.loc[df.query_index,'day'],df.day)
    df['component']=clusters.loc[df.query_index,'component'].to_numpy()
    rows=[]
    for label,q in [*df.groupby('day'),('all',df),('early',df[df.day<3]),('late',df[df.day>2]),('contacts',df[df.n_contacts>0])]:
        groups=pd.MultiIndex.from_frame(q[['day','component']])
        for k in (*list(p),'mean_four','signal_main','slate_main','interaction'):
            refs=['tiny85','tiny107','tiny108'] if k in ['tiny109','mean_four'] else ['tiny85'] if k.startswith('tiny') else [None]
            for r in refs:
                x=q[k].to_numpy()
                diff=x-q[r].to_numpy() if r else x
                c=ci(diff,np.ones(len(diff)),groups)
                cw=ci(diff,np.clip(q.pooled_odds.to_numpy(),.2,5.),groups)
                rows.append(dict(model=k,period=label,reference=r,n=len(q),ndcg=x.mean() if r else np.nan,
                     delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],weighted_delta=cw['mean']))
    values=pd.DataFrame(rows)
    values.to_csv(INDIVIDUAL/'matched.csv',index=False)
    print(values[values.period=='all'].to_string(index=False))
def variants(b,a,base,v):
    z,w,w102=anchor(b,a,base,v)
    gain=forecasts(b,OUT).astype(float).prod(axis=1)
    old=original(b).astype(float).prod(axis=1)
    p=heads(b).mean(0)
    ref=swap(b,b.v12,[p],1)
    veto=np.add.reduceat(gain*np.sign(ref-b.v12),b.starts)<=0
    d=b.d
    ph=np.load(ROOT/'results_v9/text/phrase_train.npy',mmap_mode='r')[d.rows]
    def apply(x):
        ai=predict(d.group,d.item,x,ph)
        return w102+(swap(b,ai,[p],1)-ref)
    np.testing.assert_array_equal(apply(b.blend99),w102)
    new=blend_scores(d.group,d.incumbent,gain,.01)
    ctrl=blend_scores(d.group,d.incumbent,old,.01)
    return dict(v67=z,v81=w,v102=w102,paired=apply(b.blend99+(new-ctrl)),veto=w102+np.repeat(veto,b.sizes)*(b.v12-ref),blend=apply(new))
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser();cli.add_argument('mode',choices=['individual','ensemble'])
    if cli.parse_args().mode=='individual':individual()
    else:run('v109/verify.py',SPEC,variants,OUT,NAMES)
