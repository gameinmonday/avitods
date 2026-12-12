"""Cross-fit only the V146 correction by Russian product lemma and time. No raw queries are saved."""
from functools import lru_cache
import hashlib,json
from v146.fit import ROOT,np,pd,write,fit,training,anchor,PreparedNDCG,SPEC,OUT as MODEL
from v138.cache import dataset
from v134.grammar import TOKEN,PREP,norm,noun
from v27.uncertainty import ci
OUT=ROOT/'results_v146/by_product'
@lru_cache(None)
def key(q):
    for x in TOKEN.findall(norm(q)):
        if x in PREP:break
        p=noun(x)
        if p is not None:return 'noun:'+norm(p.normal_form)
    return 'other:'+norm(q)
def subset(data,fold):
    x,mass,width,labels=data
    keep=labels!=fold
    rows=np.repeat(keep,width)
    return x[rows],mass[rows],width[keep]
def audit():
    OUT.mkdir(parents=True,exist_ok=True)
    g=np.load(ROOT/'cache/g_train.npy',mmap_mode='r')
    ix=np.flatnonzero(np.r_[True,g[1:]!=g[:-1]])
    ids=[]
    pos=0
    for batch in pd.read_csv(ROOT/'data/train.csv.gz',usecols=['query'],keep_default_na=False,chunksize=100000):
        size=len(batch);sl=ix[(ix>=pos)&(ix<pos+size)]-pos
        ids.extend(key(q) for q in batch['query'].to_numpy()[sl])
        pos+=size
    assert pos==len(g) and len(ids)==len(ix)
    keys,levels=pd.factorize(np.asarray(ids))
    folds=np.array([int.from_bytes(hashlib.sha256(k.encode()).digest()[:4],'big')%5 for k in levels])[keys]
    assert np.array_equal(ix,np.sort(ix))
    ref=pd.read_csv(MODEL/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    history=[];params=[];scores=[]
    for day in range(5):
        b,a,z=dataset(day)
        base,prior,role,code=anchor(b,a,z)
        head=np.repeat(np.logical_or.reduceat(role==1,b.starts),b.sizes)
        eligible=(role==2)&head&(a[:,8]==0)
        x=np.column_stack([eligible&(code>=2),eligible&(code==1)])
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        chosen=m.ideal>0
        days=SPEC['schedule'][str(day)]
        prod=np.searchsorted(ix,b.d.rows[b.starts])
        np.testing.assert_array_equal(ix[prod],b.d.rows[b.starts])
        f=folds[prod]
        common,slope=fit([history[k][:3] for k in days],2)
        frozen=json.loads((MODEL/f'fit_{day}.json').read_text())['separate']['coefficient']
        np.testing.assert_allclose(common,frozen,atol=2e-9,rtol=0.)
        actual=m.per_query(base+x@common)[chosen]
        np.testing.assert_array_equal(actual,ref.loc[m.group_ids[chosen],'separate'])
        coeff=[]
        for hold in range(5):
            d=[subset(history[k],hold) for k in days]
            beta,scale=fit(d,2)
            coeff.append(beta)
            params.append(dict(day=day,fold=hold,train_slates=sum(len(k[2]) for k in d),eval_slates=int(((f==hold)&chosen).sum()),purpose_penalty=.14-beta[0],other_penalty=-beta[1],slope=scale))
        cf=base+(np.array(coeff)[np.repeat(f,b.sizes)]*x).sum(1)
        scores.append(pd.DataFrame(dict(day=day,product=keys[prod][chosen],fold=f[chosen],v142=m.per_query(base)[chosen],v146=actual,held_out=m.per_query(cf)[chosen])))
        history.append((*training(b,base,x,16),f[chosen]))
        print(day,len(actual),flush=True)
    pd.DataFrame(params).to_csv(OUT/'coefficients.csv',index=False)
    s=pd.concat(scores,ignore_index=True)
    rows=[]
    for p,q in [*s.groupby('day'),('all',s),('calibrated',s[s.day>=2]),('late',s[s.day>=3]),*[(f'fold_{j}',q) for j,q in s.groupby('fold')]]:
        for col in ['v146','held_out']:
            d=q[col]-q.v142
            by=d.groupby(q['product']).sum()
            n=q.groupby('product').size()
            other=(d.sum()-by)/(len(d)-n)
            c=ci(d.to_numpy(),np.ones(len(d)),q['product'].to_numpy())
            rows.append(dict(period=p,model=col,n=len(q),products=len(by),ndcg=q[col].mean(),v142=q.v142.mean(),delta=d.mean(),low95=c['ci95'][0],high95=c['ci95'][1],
                             improved_products=int((by>1e-14).sum()),worse_products=int((by< -1e-14).sum()),leave_one_min=other.min(),leave_one_max=other.max(),
                             best_product_fraction=by.max()/d.sum() if d.sum()>0 else 0.))
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/'summary.csv',index=False)
    print(tab[tab.period.isin(['all','calibrated','late'])].to_string(index=False))
    write(OUT/'design.json',dict(groups='First eligible query noun, pymorphy3 normal form. If none, exact normalized query. Five folds from the first four SHA-256 bytes modulo five.',
       schedule=SPEC['schedule'],scope='Only V146 coefficients exclude the held-out fold. Underlying frozen scores are unchanged. Reused data, descriptive intervals clustered by product over days.'))
if __name__=='__main__':audit()
