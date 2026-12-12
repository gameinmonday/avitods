"""Aggregate-only retrospective audit. Run from the project root on one CPU."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[name]='1'
import json,resource
from v218.panel import OUT,ROOT,REFS,source,np,pd,sha
from v218.occupancy import append,visibility,PEERS
from v218.transfer import estimate
from v218.segments import aggregate,coverage
from v218.dependence import main as dependence
from v218.augmented import main as augmented
from v218.bounds import audit as bounds
from v218.leader import main as leaders
from v218.support import windows,placebo

def inputs():
    files=['data/train.csv.gz','data/test.csv.gz','results_v209/combined/per_query.csv.gz',
           'results_v183/families/per_query.csv.gz','results_v21/audit/clusters.csv.gz',
           'results_v201/decision/follow/scores.npy','results_v183/decision/expensive/scores.npy',
           'results_v209/decision/joint/scores.npy','results_v7/fixed01/submission-top10.txt']
    return {f:sha(ROOT/f) for f in files}

def validate(train,test):
    t=pd.read_csv(OUT/'transport.csv',float_precision='round_trip')
    ref=pd.read_csv(ROOT/'results_v209/combined/pairs.csv',float_precision='round_trip').query("model=='joint' and ref=='v201'")
    for period in ['all','late']:
        expected=ref[ref.period==period].iloc[0]
        u=t[(t.period==period)&(t.reference=='v201')&(t.target=='pooled')].set_index('method')
        np.testing.assert_allclose([u.loc['unweighted','delta'],u.loc['prior_v11','delta']],
                                   [expected.delta,expected.weighted],rtol=0.,atol=2.e-15)
    slots=json.loads((ROOT/'results_v209/decision/vs_v201.json').read_text())
    for col,value in [('changed_top1',test.v201_first.sum()),('changed_top10_set',test.v201_set.sum()),
                      ('changed_positions',test.v201_positions.sum()),('changed_top10_order',(test.v201_positions>0).sum())]:
        assert value==slots[col],col
    for d,g in test.groupby('day'):
        record=slots['by_day'][str(d)]
        assert int(g.v201_positions.sum())==record['rows']
        assert int((g.v201_positions>0).sum())==record['queries']
    for col,kind in [('delta','ndcg'),('contacts','contact')]:
        obs=pd.read_csv(OUT/'augmented.csv',float_precision='round_trip')
        pairs=obs[(obs.outcome==kind)&obs.period.isin(['all','late'])].set_index(['period','reference'])
        control=t[(t.method=='matched')&(t.target=='pooled')].set_index(['period','reference'])
        np.testing.assert_allclose(control.loc[pairs.index,col],pairs.weighted,rtol=0.,atol=2.e-15)
    assert (t.ess<=t.n+1.e-6).all() and (t.weighted_win_share+t.weighted_loss_share<=1.+1.e-12).all()
    assert len(train)==95040 and train.eligible.sum()==31292 and len(test)==29368
    assert not any(c in test for c in ('eligible','v209','n_contacts','v201','v183','blend99'))
    for path in OUT.glob('*.csv'):
        x=pd.read_csv(path)
        forbidden={'query','query_index','search_id','item_id','phrase','anchor','component','category','row_id','hash'}
        assert not forbidden.intersection(x.columns),path
        assert len(x)<1000

def main():
    before=inputs()
    np.testing.assert_allclose(visibility(6,2),[0.,.4,.7,.9,1.,1.],rtol=0.,atol=1.e-14)
    train,test=source()
    append(train,'train')
    append(test,'test')
    coverage(train,test)
    estimate(train,test)
    aggregate(train,test)
    leaders(train,test)
    windows(train,test)
    placebo(train)
    dependence(train,test)
    bounds(train,test)
    augmented(train,test)
    validate(train,test)
    assert before==inputs()
    meta=dict(verified_queries=31292,displayed_train=95040,displayed_test=29368,validation='Every OOF metric checked against archived values. V209 test movements, historical and prior-V11 contrasts verified.',
              assumptions='Fixed reused OOF days and unlabeled test. Conditional response stability is unverified. No target treatment or deployment change.',
              standard_peers=PEERS,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'v218').glob('*.py'))},
              input_sha256=before,aggregates={p.name:sha(p) for p in sorted(OUT.glob('*.csv'))},
              max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    assert meta['max_rss_kib']<2_000_000
    (OUT/'audit.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Verified',len(meta['aggregates']),'aggregate tables, maximum RSS KiB',meta['max_rss_kib'],flush=True)

if __name__=='__main__':main()
