"""Use an independent neural assessment to review the V238 posterior policy."""
import json
from v238.material import history as subset_history
from v238.model import fit as subset_fit,report
from v238.checks import score as proposal
from v239.train import load,DIR,OUT,ROOT,write,digest,torch
from v239.policy import np,inputs,forecast,priors
from v237.diagnose import graph,edges,forecasts
from v233.base import current,dataset,pd,PreparedNDCG
from time import perf_counter
def prepare(max_h):
    history=[]
    for h in range(1,max_h+1):
        history.append(subset_history(h-1))
        file=DIR/f'subset_{h}.json'
        if file.exists():continue
        model=subset_fit(history)
        expected=json.loads((ROOT/f'results_v238/slate/model_{h}.json').read_text())
        assert report(model)==expected
        write(file,{k:model[k].tolist() for k in ['coef','posterior','table']})
        print('checked V238',h,flush=True)
def subset(h):
    return {k:np.asarray(v,dtype=np.float64) for k,v in json.loads((DIR/f'subset_{h}.json').read_text()).items()}
def moves(b,s,v):
    # Return the original upper and lower row of each V238 posterior exchange.
    i,j,r=edges(b,s,maximum=9)
    moved=(s[i]>v[i])&(s[j]<v[j])
    i=i[moved];j=j[moved]
    np.testing.assert_array_equal(v[i],s[j])
    np.testing.assert_array_equal(v[j],s[i])
    assert np.sum(s!=v)==2*len(i)
    return i,j
def assess(b,s,v,h,outputs):
    i,j=moves(b,s,v)
    a=priors(b,s,h)
    d=outputs[:,j].astype(np.float64)-outputs[:,i]
    engagement=a[j,0]-a[i,0]+.20*d[:,:,0]
    contact=a[j,1]-a[i,1]+.50*d[:,:,1]
    repeat=d[:,:,2]
    def high(x):return x.mean(0)>x.std(0)
    def positive(x):return x.mean(0)>0.
    # No fitted threshold. A negative-transfer control never reads the
    # unused third head, which has not been trained in this case.
    ok={'veto':~high(-contact),'affirm':positive(contact),
        'joint':positive(contact)&positive(engagement),
        'stable':high(contact),'safe':~(high(-engagement)|high(-contact)),
        'hesitation':~high(repeat),'opposite':high(-repeat)}
    result={}
    for k,selected in ok.items():
        w=s.copy()
        p=i[selected];q=j[selected]
        w[p]=s[q];w[q]=s[p]
        result[k]=w
    return result
def run():
    torch.set_num_threads(1)
    prepare(2)
    rows=[]
    table=pd.read_csv(ROOT/'results_v238/slate/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    for day in [1,2]:
        b,a,z=dataset(day)
        s=current(b,a,z)
        h=forecasts(b)
        x=inputs(b,a)
        v=proposal(b,a,s,h,subset(day))
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=m.ideal>0
        y=b.d.y.astype(float)
        np.testing.assert_array_equal(m.per_query(v)[ok],table.loc[m.group_ids[ok],'posterior'])
        ref=m.per_query(s)[ok]
        den=np.repeat(m.ideal.clip(min=1.),b.sizes)
        _,r=graph(b,s)
        def discount(k):return np.where(k<10,1./np.log2(2+k),0.)
        prior=discount(r)
        for network in ['multi','control']:
            outputs=forecast(x,load(day)[network])
            options=assess(b,s,v,h,outputs)
            if network=='multi':options['proposal']=v
            for key,score in options.items():
                if network=='control' and key in ['hesitation','opposite']:continue
                _,p=graph(b,score)
                assert np.all(abs(p-r)<=1) and np.all((p<10)==(r<10))
                change=(discount(p)-prior)*y/den
                delta=np.add.reduceat(change,b.starts)[ok]
                rows.append(dict(day=day,network=network,term=key,n=len(ref),exchanges=int((r!=p).sum()//2),
                    gain=delta.sum(),contact=change[y==3].sum(),wins=int((delta>1.e-14).sum()),
                    losses=int((delta< -1.e-14).sum()),touched=int(((r!=p)&(y==3)).sum())))
            del outputs,options
        print('evaluated',day,flush=True)
        del b,a,z,s,h,x,v
    daily=pd.DataFrame(rows);cols=['network','term']
    daily.to_csv(OUT/'hybrid_daily.csv',index=False)
    m=daily.groupby(cols).sum().drop(columns='day')
    m[['gain','contact']]=m[['gain','contact']].div(m.n,axis=0)*1.e6
    frame=m.join(daily.assign(delta=daily.gain/daily.n*1.e6).pivot(index=cols,columns='day',values='delta'))
    frame.to_csv(OUT/'hybrid.csv')
    print(frame.round(2).to_string())
if __name__=='__main__':run()
