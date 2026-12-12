"""Decompose paired gains into direct contacts and openings, also evaluate contact-conditioned vetoes."""
from v105.history import anchor,ROOT,write,run,np,pd,details
from v109.verify import forecasts
from v109.verify import heads,swap,OUT as MODEL
from evaluate import PreparedNDCG
import json
OUT=ROOT/'results_v111/contacts'
NAMES=['conditional','agreement','intensity']
SPEC=dict(primary='conditional',anchor='V109 veto',motivation='The V109 veto reduced NDCG on slates with contacts. Separate direct contact effects and changes in other openings. Check whether preserving swaps with an increasing estimated contact fraction can avoid the observed debit.',
    rule='Keep the swap when the incoming item has higher P(contact given action) under the mean V6 heads, or require all three independently; third control protects pairs with more than a 1.5x increase of contact probability. Only cases that V109 would have undone can change.',
    gate='Early, D3 3/5 parts, D4, late, all, shifted late and all positive relative to V109. Positive contact-stratum effect, nonnegative direct contact component. Stress before release.')
def decompose(b,models):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0;query=np.flatnonzero(ok)
    contact=np.maximum.reduceat(b.d.y,b.starts)[ok]==3
    width=np.minimum(b.sizes[ok],10)
    starts=np.cumsum(width)-width
    r=np.arange(width.sum())-np.repeat(starts,width)
    loc=np.repeat(b.starts[ok],width)+r
    weight=m.discount[r]/np.repeat(m.ideal[ok],width)
    def parts(x):
        idx=np.lexsort((b.d.item,-x,b.d.group))[loc]
        y=b.d.y[idx]
        clicks=np.add.reduceat((y==1)*weight,starts)
        contacts=np.add.reduceat((y==3)*3*weight,starts)
        np.testing.assert_allclose(clicks+contacts,m.per_query(x)[ok],atol=5e-16,rtol=0)
        return y,clicks,contacts
    res=[]
    for name,score in models.items():
        y,click,cont=parts(score)
        for ref in (['v102'] if name=='v109' else ['v109'] if name!='v102' else []):
            z,rc,rt=parts(models[ref])
            dc=click-rc;dt=cont-rt
            changed=(z==3)!=(y==3)
            res.append(dict(day=int(b.d.name),model=name,ref=ref,n=len(query),contact_slates=int(contact.sum()),
                          n_contact_slots_changed=int(changed.sum()),contact_in=int(((y==3)&changed).sum()),
                          contact_out=int(((z==3)&changed).sum()),positive_contact_dcg=int((dt>1e-14).sum()),
                          negative_contact_dcg=int((dt< -1.e-14).sum()),click_gain=float(dc.sum()),
                          contact_gain=float(dt.sum()),click_gain_in_contact_slates=float(dc[contact].sum()),
                          delta=float((dc+dt).mean())))
    write(OUT/f'direct_{b.d.name}.json',res)
def variants(b,a,base,v):
    z,w,w102=anchor(b,a,base,v)
    ph=forecasts(b,MODEL).astype(float)
    p=heads(b)
    raw=p.mean(0)
    ref=swap(b,b.v12,[raw],1)
    change=b.v12-ref
    difference=lambda x:np.add.reduceat(x*(-np.sign(change)),b.starts,axis=-1)
    cancel=difference(ph.prod(axis=1))<=0
    c=raw[:,2]/(raw[:,1]+raw[:,2]).clip(min=1.e-9)
    f=p[:,:,2]/(p[:,:,1]+p[:,:,2]).clip(min=1.e-9)
    keep=dict(conditional=difference(c)>0,agreement=(difference(f)>0).all(0),
              intensity=difference(np.log(raw[:,2].astype(float).clip(1.e-10)))>np.log(1.5))
    out=dict(v102=w102,v109=w102+np.repeat(cancel,b.sizes)*change)
    for k,t in keep.items():out[k]=w102+np.repeat(cancel&~t,b.sizes)*change
    decompose(b,out)
    return dict(v67=z,v81=w,**out)
def against(out,names):
    df=pd.read_csv(out/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(MODEL/'per_query.csv.gz',usecols=['query_index','veto'],float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(df.v109,ref.loc[df.query_index,'veto'])
    stats={}
    for k in names:
        s=details(df.drop(columns='v15').rename(columns={'v109':'v15',k:'candidate'}))
        stats[k]=json.loads(json.dumps(s).replace('v15','v109'))
        print(k,'vs V109',[round(y['vs_v15']['mean']*1e6) for y in s['days'].values()],s['fold_wins'],*[round(s[p][col]['mean']*1e6) for p in ['all','late','contacts'] for col in ['vs_v15','weighted_vs_v15']])
    write(out/'against_v109.json',stats)
if __name__=='__main__':
    run('v111/contacts.py',SPEC,variants,OUT,NAMES)
    against(OUT,NAMES)
    f=pd.DataFrame([r for i in range(5) for r in json.loads((OUT/f'direct_{i}.json').read_text())])
    table=f.drop(columns=['day','delta']).groupby(['model','ref']).sum()
    table['delta']=(table.contact_gain+table.click_gain)/table.n
    table.to_csv(OUT/'direct.csv')
    print(table.to_string())
