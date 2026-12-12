"""Recompute the orders on mixed-profile displays and reconcile against every archived V211 mask."""
import sys
from v214.order import OUT,NAMES,ALL,intervene,local,V209,PRIOR,np,pd,ROOT,ordered,changes,write,digest
from v211.context import mixed,PreparedNDCG
from v211.profiles import candidates as control
from v204.early import proxy
from v204.rules import plans,masks
from v201.sequence import continuous,signals,codes
from v200.evaluate import CUTS,compact,stream,source,observe,scenarios,report
DEST=OUT.parent/'checks'
def collect(key):
    b,a,complete,m,ok,meta=source(key)
    full=stream(key)
    np.testing.assert_allclose(full[0],complete,rtol=0,atol=2.e-15)
    changed=mixed(b,a)
    sub,ix=compact(b,changed&ok)
    state=local(b,a,int(b.d.name),key=='gap')
    inactive=~np.repeat(changed,b.sizes)
    assert all((np.abs(v[inactive])<1.e-12).all() for v in state.values())
    state={k:v[ix] for k,v in state.items()}
    y=PreparedNDCG(sub.d.group,sub.d.item,b.d.y[ix])
    valid=y.ideal>0
    assert valid.all() and valid.sum()==changed[ok].sum()
    titles=codes()[sub.d.rows]
    support=masks(proxy(b,key=='gap')[ix])
    terms={}
    for h in CUTS:
        v=a[ix].copy()
        v[(v[:,8]>0)&(v[:,10]<h),8]=0
        terms[h]=signals(sub,v,titles),plans(support,v[:,8]==0)['directed'],changes(sub,v)['combined']
    names=[*NAMES,'old_history','old_balanced','old_level']
    # Unchanged eligible displays remain in the denominator with all four deltas zero.
    delta={k:np.zeros((len(full),len(meta),4)) for k in names}
    for i,base in enumerate(full):
        cut=CUTS[(i-1)%len(CUTS)] if i else 0
        v,cat,price=terms[cut]
        s=continuous(sub,base[ix],v)
        pred=intervene(sub,s,cat,price,state)
        ranking=pred.pop('v209')
        original=ordered(sub,s,ranking)
        earlier=control(sub,original,state)
        for k in ['history','balanced','level']:pred['old_'+k]=earlier[k]
        ref=observe(sub,y,valid,original)
        if i==0 and key!='gap':
            t=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[meta.index]
            np.testing.assert_allclose(ref[:,0],t.loc[changed[ok],'v209'],rtol=0,atol=2e-15)
            for k in NAMES:np.testing.assert_array_equal(t.loc[~changed[ok],k],t.loc[~changed[ok],'v209'])
        for k in names:
            np.testing.assert_array_equal(pred[k]>-10,ranking>-10)
            measured=observe(sub,y,valid,pred[k])
            np.testing.assert_array_equal(measured[:,2:],ref[:,2:])
            if i==0 and key!='gap' and k in NAMES:
                np.testing.assert_allclose(measured[:,0],t.loc[changed[ok],k],rtol=0,atol=2.e-15)
            delta[k][i,changed[ok]]=measured-ref
    # Compare each prior model and all mask repetitions against V211's full-array replay.
    prev=PRIOR.parent/'checks'
    table=pd.read_csv(prev/f'{key}.csv',dtype={'scenario':str}).set_index(['model','scenario'])
    reps=pd.read_csv(prev/f'{key}_masks.csv').set_index(['model','rep'])
    for k in ['history','balanced','level']:
        vals,draws=scenarios(delta.pop('old_'+k))
        for mode,x in vals.items():
            prior=table.loc[(k,mode),:]
            np.testing.assert_allclose(x[:,:2].mean(0),[prior.delta,prior.contact_delta],rtol=0,atol=2.e-15)
        np.testing.assert_allclose(draws[:,:,:2].mean(1),reps.loc[k].sort_index()[['delta','contact_delta']],rtol=0,atol=2.e-15)
    if key=='gap':
        ref=pd.read_csv(OUT.parent/'gap/vs_v209.csv').set_index('model')
        for k in NAMES:assert abs(delta[k][0,:,0].mean()-ref.at[k,'delta'])<1.e-14
    print(key,'verified',len(full),'masked rankings for',int(valid.sum()),'mixed of',len(meta),'eligible',flush=True)
    return dict(v183=np.zeros_like(delta[NAMES[0]]),**delta),meta
def evaluate(keys):
    DEST.mkdir(exist_ok=True,parents=True)
    data={};metadata={}
    def emit(tag,tasks):
        summary,draws=report(data,metadata,NAMES,tasks)
        def output(rows,suffix,key):
            table=pd.DataFrame(rows).drop(columns=['v183'])
            ref=pd.read_csv(V209.parent/f'checks/{tag}{suffix}.csv').query("model=='joint' and ref=='v201'").set_index(key)
            table['v209']=table[key].map(ref.ndcg)
            assert np.isfinite(table.v209).all()
            table['ndcg']=table.v209+table.delta
            table.to_csv(DEST/f'{tag}{suffix}.csv',index=False)
            return table
        t=output(summary,'','scenario')
        q=output(draws,'_masks','rep')
        print(tag,t[t.scenario=='test_mix'].set_index('model')[['ndcg','delta','low95','high95','weighted','contact_delta']].round(7).to_string(),
            q.assign(win=q.delta>0).groupby('model').win.sum().to_dict(),flush=True)
    for k in keys:
        data[k],metadata[k]=collect(k)
        emit(k,[k])
    if 'd3' in keys and 'd4' in keys:emit('late',['d3','d4'])
    write(DEST/'recipe.json',dict(keys=keys,reference='V209 joint',models=NAMES,
           source_sha256={k:digest(ROOT/k) for k in ('v214/masked.py','v214/order.py','v211/masked.py','v211/profiles.py','v211/context.py','v209/checks.py','v200/evaluate.py')},
           intervention='Repeated masks of earlier search matches and item-view cutoffs. The V207 logits and aggregated category profile fields are frozen. Recompute the rankings on complete eligible mixed-profile displays. Other displays have zero change and are retained for means and intervals. Validate paired changes against V211 for three prior orders and every mask, then add mean changes to the archived V209 aggregate scores.'))
if __name__=='__main__':evaluate(sys.argv[1:] or ['gap','d3','d4'])
