"""Reproduce the aggregate V227 audit without reading a V225 test vector."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[name]='1'
from itertools import product
from v227.panel import OUT,ROOT,REFS,np,pd,resource,json,sha,load
from v227.robust import linked,actions,family
from v227.transfer import coverage,report
from v227.stress import limits,report as stress

def files():
    paths=['data/train.csv.gz','data/test.csv.gz','results_v21/audit/clusters.csv.gz',
           'results_v225/stack/per_query.csv.gz','results_v222/vote/per_query.csv.gz',
           'results_v209/combined/per_query.csv.gz','v223/measures.py','v223/audit.py',
           'v218/occupancy.py','v218/metrics.py','v218/weights.py','v218/dependence.py',
           *[f'results_v223/measures/day{d}.npz' for d in range(5)]]
    return {f:sha(ROOT/f) for f in paths}

def verify_coverage(part,f):
    old=ROOT/'results_v223/audit'
    audit=json.loads((old/f'{part}.json').read_text())
    for d,frame in f.groupby('day'):
        seen=audit['days'][str(d)]['memory']
        assert frame.exposed.sum()==seen['queries'] and frame.bonus_count.sum()==seen['rows']
    ref=pd.read_csv(old/f'coverage_{part}.csv').query("model=='memory'").set_index('family')
    counts=f.groupby('query_family').exposed.agg(['size','sum'])
    np.testing.assert_array_equal(counts['size'],ref.loc[counts.index,'total'])
    np.testing.assert_array_equal(counts['sum'],ref.loc[counts.index,'affected'])

def check():
    table=pd.read_csv(OUT/'contrasts.csv',float_precision='round_trip',dtype={'period':str})
    direct=pd.read_csv(OUT/'actions.csv',float_precision='round_trip',dtype={'period':str})
    for ref in ['v209','v222']:
        prior=pd.read_csv(ROOT/f'results_v225/stack/vs_{ref}.csv',dtype={'period':str},float_precision='round_trip')
        prior=prior[prior.model=='memory'].set_index('period')
        for method,measure in [('unweighted','delta'),('prior_v11','weighted_delta')]:
            s=table[(table.reference==ref)&(table.method==method)].set_index('period')
            np.testing.assert_allclose(s.delta,prior.loc[s.index,measure],rtol=0.,atol=2.e-15)
            if method=='unweighted':
                act=direct[direct.reference==ref].set_index('period')
                np.testing.assert_allclose(s.loc[act.index,'delta'],act.delta,rtol=0.,atol=2.e-14)
    d=pd.read_csv(OUT/'stages.csv',float_precision='round_trip').pivot(index=['period','method'],columns='stage',values='delta')
    np.testing.assert_allclose(d.inside_minus_v222+d.v225_minus_inside,d.v225_minus_v222,rtol=0.,atol=1.e-14)
    np.testing.assert_allclose(d.v222_minus_v209+d.v225_minus_v222,d.v225_minus_v209,rtol=0.,atol=1.e-14)
    # Independent exhaustive enumeration of all corner weights on small families.
    rng=np.random.default_rng(227)
    for n in range(2,10):
        mass=rng.uniform(.25,1.,n);gain=rng.uniform(-1.,1.,n)
        for k in (2.,4.,8.):
            a=np.array(list(product([1.,k],repeat=n)))
            values=(a@gain)/(a@mass)
            np.testing.assert_allclose(limits(mass,gain,k),[values.min(),values.max()],atol=1.e-13,rtol=0.)
    for file in OUT.glob('*.csv'):
        h=pd.read_csv(file)
        forbidden={'query','query_index','search_id','item_id','phrase','anchor','component','category','row_id','hash','title','links'}
        assert not forbidden.intersection(h.columns),file
        assert len(h)<1000

def main():
    before=files()
    train,test,edges=load()
    train=linked(train,edges)
    assert len(train)==95040 and train.eligible.sum()==31292
    assert not set(['eligible','v225','v222','v209','blend99']).intersection(test.columns)
    verify_coverage('train',train)
    verify_coverage('test',test)
    c=train.loc[train.exposed,'category'].value_counts().index[0]
    for f in [train,test]:f['main_category']=f.category==c
    actions();family(train,test);coverage(train,test)
    report(train,test);stress(train,test)
    check()
    assert before==files()
    info=dict(eligible=31292,training_displays=95040,test_displays=29368,used_test_scores=False,
             validation='Per-query OOF contrasts and prior odds agree with V225. Checked direct actions and V223 coverage by day and product family. No target ranking inferred from test exposure.',
             limitations='All five days reused. Product-family proxies may overlap. Fixed-weight uncertainty and mixture stresses are retrospective diagnostics only.',
             rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             inputs=before,sources={p.name:sha(p) for p in sorted((ROOT/'v227').glob('*.py'))},
             tables={p.name:sha(p) for p in sorted(OUT.glob('*.csv'))})
    assert info['rss_kib']<1_550_000
    (OUT/'audit.json').write_text(json.dumps(info,indent=2)+'\n')
    print('Verified',len(info['tables']),'aggregate tables, peak KiB',info['rss_kib'],flush=True)

if __name__=='__main__':main()
