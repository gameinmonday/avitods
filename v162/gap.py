"""Freeze V162 conflict on unlabeled D4, then replay rank movements on the D0-only baseline."""
import argparse
from pathlib import Path
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch
from v156 import gap as common
from v156.gap import (s,np,pd,previous,replay_directory,text_delta,columns,restore142,restore146,restore150)

OUT=s.PROJECT/'results_v162/gap'
NAME='conflict'


def validate(dst,scratch,work):
    from v162 import parse
    from v162.trial import changes,fixtures
    from evaluate import group_starts
    fixtures()
    raw=dst/'data/test.csv.gz'
    assert 'target' not in pd.read_csv(raw,nrows=0).columns
    rows=np.load(work/'provenance/test_rows.npy')
    assert len(rows)==646811 and np.all(np.load(dst/'cache/day_test.npy')==4)
    with patch.multiple(parse,ROOT=dst,OUT=scratch):
        parse.prepare('test')
    labels=np.load(scratch/'test.npy')
    np.testing.assert_array_equal(labels,np.load(parse.OUT/'train.npy',mmap_mode='r')[rows])
    a=np.load(dst/'cache/X_test.npy',mmap_mode='r')
    group=np.load(dst/'cache/g_test.npy',mmap_mode='r')
    starts=group_starts(group)
    b=SimpleNamespace(starts=starts,sizes=np.diff(np.r_[starts,len(a)]))
    competitor=np.repeat(np.logical_or.reduceat((labels&parse.COMPATIBLE)>0,starts),b.sizes)
    candidate=((labels&parse.OPPOSITE)>0)&competitor
    offsets={'flags':candidate};counts={}
    for cut in s.CUTS:
        x=a[:,:11].copy()
        x[(x[:,8]>0)&(x[:,10]<cut),8]=0
        delta=changes(b,x,labels)[NAME]
        active=candidate&(x[:,8]==0)
        np.testing.assert_array_equal(delta,-.35*active)
        offsets[f'{NAME}_{cut}']=-35*active.astype(np.int8)
        counts[str(cut)]={'rows':int(active.sum()),'queries':int(np.logical_or.reduceat(active,starts).sum())}
    file=scratch/'adjustments.npz'
    np.savez_compressed(file,**offsets)
    info=dict(prediction_days=[4],fit_days=[],fields=['category','query','title','user_item_views_7d','user_item_hours_since_view'],
              inputs={name:s.sha(dst/name) for name in ('data/test.csv.gz','cache/X_test.npy','cache/g_test.npy')},
              counts=counts,features=s.sha(scratch/'test.npy'),adjustments=s.sha(file),
              source={p:s.sha(s.PROJECT/p) for p in ('v162/parse.py','v162/trial.py','v34/style.py')})
    s.write_json(scratch/'history.json',info)
    print('Unlabeled D4 features verified',counts,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('validate','freeze','measure'))
    cli.add_argument('--isolated',type=Path,default=Path('/tmp/scoring98'))
    cli.add_argument('--work',type=Path,default=Path('/tmp/gap98'))
    cli.add_argument('--scratch',type=Path,default=Path('/tmp/v162-gap-replay'))
    args=cli.parse_args()
    dst=args.isolated.resolve();work=args.work.resolve();scratch=args.scratch.resolve()
    assert dst!=s.PROJECT and (dst/'.isolated98').read_text()==str(work)
    assert all(not scratch.is_relative_to(root) for root in (dst,work,s.PROJECT))
    scratch.mkdir(exist_ok=True,parents=True)
    if args.stage=='validate':
        return validate(dst,scratch,work)
    sys.path.insert(0,str(dst))
    import v107,v108,v109,v118
    for pkg in (v107,v108,v109,v118):
        pkg.__path__=[str(s.PROJECT/pkg.__name__)]
    (freeze if args.stage=='freeze' else measure)(dst,scratch,work)


def freeze(dst,scratch,work):
    from v27 import uncertainty as u
    from v118.skip import adjustment
    from v118.trajectory import keys
    assert u.ROOT==dst
    receipt=json.loads((scratch/'history.json').read_text())
    for d,root in [('inputs',dst),('source',s.PROJECT)]:
        for path,h in receipt[d].items():assert s.sha(root/path)==h
    assert s.sha(scratch/'adjustments.npz')==receipt['adjustments']
    old=dst/'shift109';t142=dst/'shift142';t150=dst/'shift150'
    control=json.loads((old/'candidate.json').read_text())
    assert s.sha(old/'veto.npy')==control['sha256']
    text=json.loads((t150/'text.json').read_text())
    assert text['input_sha256']==receipt['inputs']['data/test.csv.gz']
    assert text['offsets_sha256']==s.sha(t150/'offsets.npz')
    fitted=json.loads((t150/'validated.json').read_text())
    assert fitted['dates']==[0] and fitted['coef']==[-.30,0.]
    lang=json.loads((t142/'text.json').read_text())
    assert text['input_sha256']==lang['input_sha256']
    role,code=[np.load(t142/k/'test.npy',mmap_mode='r') for k in ('grammar','preposition')]
    for k in ('grammar','preposition'):assert lang[k]['sha256']==s.sha(t142/k/'test.npy')
    v109=np.load(old/'veto.npy',mmap_mode='r')
    v118=np.load(dst/'shift118/intermittent.npy',mmap_mode='r')
    assert v109.shape==v118.shape==(61,19084,10)
    original_freeze,original_previous,rank=s.freeze,u.prior_rows,s.top_tens
    state={};runs={};slots=[];ranks=[]
    def track(clock,keep):
        result=original_previous(clock,keep)
        state.update(links=result)
        return result
    def forward(dst,trial_folder,work,observer):
        v142=restore142(dst,v118)
        v146=restore146(dst,v118)
        v150=restore150(dst,v146)
        def collect(b,a,encoder,rep,j,base):
            assert b.d.y is None
            vectors=[]
            def save(e,x):
                assert e is encoder
                vectors.append(x)
                return rank(e,x)
            with patch.object(s,'top_tens',new=save):
                observer(b,a,encoder,rep,j,base)
            assert len(vectors)==2
            i=0 if rep<0 else 1+len(s.CUTS)*rep+j
            assert i not in runs
            if rep<0:state['items']=keys('test')[b.d.rows]
            np.testing.assert_array_equal(rank(encoder,vectors[-1]),v109[i])
            cut=s.CUTS[j]
            x=a[:,:17].copy()
            x[(x[:,8]>0)&(x[:,10]<cut),8]=0
            prior=vectors[-1]+adjustment(b,x,prior=state['links'],item=state['items'])
            np.testing.assert_array_equal(rank(encoder,prior),v118[i])
            flags=columns(b,x,role,code)
            purpose=text_delta(b,x,role,code)['purpose']
            np.testing.assert_array_equal(purpose,-.14*flags[:,0])
            intermediate=prior+purpose
            np.testing.assert_array_equal(rank(encoder,intermediate),v142[i])
            calibrated=intermediate+flags@fitted['coef']
            np.testing.assert_array_equal(rank(encoder,calibrated),v146[i])
            with np.load(t150/'offsets.npz') as offsets:
                anchor=calibrated+offsets[f'both_{cut}']/100.
            np.testing.assert_array_equal(rank(encoder,anchor),v150[i])
            with np.load(scratch/'adjustments.npz') as offsets:
                delta=offsets[f'{NAME}_{cut}']/100.
                np.testing.assert_array_equal(delta,-.35*(offsets['flags']&(x[:,8]==0)))
            changed=rank(encoder,anchor+delta)
            active=np.logical_or.reduceat(delta!=0,b.starts)
            movement=np.any(changed!=v150[i],axis=1)
            assert not (movement&~active).any()
            slots.append(i*len(active)+np.flatnonzero(movement))
            ranks.append(changed[movement])
            if i==0:state['vs109']=int(np.any(changed!=v109[i],axis=1).sum())
            runs[i]=dict(rep=rep,hours=cut,rows=int((delta!=0).sum()),queries=int(active.sum()),changed=int(movement.sum()))
        original_freeze(dst,trial_folder,work,observer=collect)
    with replay_directory(scratch) as trial:
        with patch.object(u,'prior_rows',new=track),patch.object(s,'freeze',new=forward):
            previous.freeze(dst,trial,work)
        assert set(runs)==set(range(len(v109)))
        assert json.loads((trial/'candidate.json').read_text())==control
        replay=json.loads((trial/'frozen.json').read_text())
        assert replay['files']==json.loads((old/'frozen.json').read_text())['files']
    file=scratch/f'{NAME}.npz'
    np.savez_compressed(file,slots=np.concatenate(slots),ranks=np.concatenate(ranks))
    manifest=dict(primary=NAME,score_dates=[4],fit_dates=[0],fitted=fitted,history=receipt,
        files={NAME:s.sha(file)},verified_v109_rankings=len(runs),verified_v118_rankings=len(runs),
        verified_v142_rankings=len(runs),verified_v146_rankings=len(runs),verified_v150_rankings=len(runs),
        v150_sha256=s.sha(t150/'both.npz'),v146_sha256=s.sha(dst/'shift146/separate.npz'),
        v142_sha256=s.sha(t142/'purpose.npz'),v118_sha256=s.sha(dst/'shift118/intermittent.npy'),
        v109_sha256=control['sha256'],control_top10_sha256=replay['files'],
        full_top10_changes={NAME:state['vs109']},masks=list(runs.values()),cutoffs=list(s.CUTS),
        weights=s.SHARES.tolist(),peak_freeze_rss_mib=replay['peak_freeze_rss_mib'])
    s.write_json(scratch/'trial.json',manifest)
    print('V162 frozen',len(runs),'rankings. Peak RSS MiB',manifest['peak_freeze_rss_mib'],flush=True)


def measure(dst,scratch,work):
    # V156 measure reads sparse changes to the verified V150 control. Its descriptive
    # metadata is specific to V156. Store the V162 description with the same numerical audit.
    save=s.write_json
    def record(path,data):
        if path==OUT/'audit.json':
            data['design']=('V162 conflict on V150 both, D0-only fitted checkpoints including V146. '
                'Rebuild linguistic flags from unlabelled D4 query, title and category. '
                'Apply a 0.35 deduction for explicit opposite audience with compatible alternative '
                'when the item has not been viewed. Recheck viewing status at each cutoff. '
                'Verify all 61 V109 through V150 rankings before opening D4 outcomes. '
                'The rule was considered after repeated inspection of these dates.')
            data['code_sha256']=s.sha(s.PROJECT/'v162/gap.py')
        return save(path,data)
    with patch.multiple(common,NAMES=(NAME,),OUT=OUT),patch.object(s,'write_json',new=record):
        common.measure(dst,scratch,work)


if __name__=='__main__':
    main()
