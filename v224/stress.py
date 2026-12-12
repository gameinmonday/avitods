"""Feed each of the artificial V221 profiles to the seven networks and the graph."""
from v221.measure import data,WORDS,shifts,continuous,signals,codes,price,apply,offsets,SCENARIOS
from v224.measure import TESTS,OUT,SEEDS,np,pd,evaluate,predict,dataset
from v224.transport import fit,OLD,TRAIN,digest,torch,json,Blocks,raw,patch
from v216.missing import encode,Fragment
from v203.data import fields
from v200.evaluate import compare
from v219.predict import adjustments
from v219.prepare import load

def recompute(b,x):
    x=x.copy()
    x[:,44]=np.abs(x[:,14])
    x[:,45]=x[:,8]>0
    x[:,46]=x[:,8]/np.maximum(x[:,7],1.)
    x[:,47]=x[:,12]-x[:,10]
    for i,j in [(48,8),(49,9)]:
        x[:,i]=np.repeat(np.add.reduceat((x[:,j]>0).astype(float),b.starts)/b.sizes,b.sizes)
    return x
def logits(d,b,x,t,s,check=False):
    ix=b.d.rows
    z=encode(x,t[ix],s[ix])
    if check:np.testing.assert_array_equal(z,d.x[ix])
    fragment=Fragment(ix,z)
    scores=[]
    for seed in SEEDS:
        model=fit.Compass(d.x.shape[1],'edge')
        prior=OLD/f'{seed}_1.pt'
        assert digest(prior)==json.loads((TRAIN/f'{seed}_1.json').read_text())['weights']
        model.load_state_dict(torch.load(prior,map_location='cpu',weights_only=True))
        with patch.object(d,'x',fragment):
            out=fit.predict(d,d.rows[d.day==4],model)[ix,0]
        if check:np.testing.assert_array_equal(out,raw(d,seed,4,1))
        assert np.isfinite(out).all()
        scores.append(out)
    return np.stack(scores).astype(float)
def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d=Blocks('train')
    b,a,_=dataset(4)
    _,t,s=fields('train')
    title=np.load(WORDS/'signatures_train.npy',mmap_mode='r')[b.d.rows,0]
    c=codes()[b.d.rows]
    graph=load('gap')
    sums=[];tests=[]
    ref=pd.read_csv(OUT.parent/'results_v221/checks/summary.csv').set_index('scenario')
    for key in ['raw',*SCENARIOS]:
        x,p=data(b,a,key)
        x=recompute(b,x)
        if key=='adapted':
            np.testing.assert_array_equal(x,aged)
            networks=aged_scores
        else:networks=logits(d,b,x,t,s,key=='raw')
        if key=='aged':aged=x;aged_scores=networks
        duplicate=p+shifts(b,x,title)['expensive']
        sequence=continuous(b,duplicate,signals(b,x,c))
        more=apply(b,sequence,offsets(b,x,True)['directed'],price(b,x))
        base=dict(v3=p,sequence=sequence,joint=more['joint'])
        g=(*adjustments(graph,x),np.zeros(len(x)))
        v,meta=evaluate(b,predict(b,base,g,networks,x))
        for k in base:assert abs(v[k][:,0].mean()-ref.at[key,k])<1e-14
        sums.append(dict(scenario=key,n=len(meta),**{k:y[:,0].mean() for k,y in v.items()}))
        for k,r in TESTS:
            tests.append(dict(scenario=key,ref=r,**compare(k,v[r],v[k],meta.component.to_numpy())))
        print('checked',key,sums[-1],flush=True)
    dest=OUT/'stress'
    dest.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(sums).to_csv(dest/'summary.csv',index=False)
    pd.DataFrame(tests).rename(columns={'v183':'baseline'}).to_csv(dest/'paired.csv',index=False)
if __name__=='__main__':run()
