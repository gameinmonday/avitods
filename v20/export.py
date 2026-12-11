"""Export named candidates. Use the organizer's packer and verify all top-ten positions."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from v19.bench import ROOT,write,digest
from v15.metric_boundary import Boundary
from v15.metric_submit import diff, PackingReference, export_files, KEYS,TYPES,verified_reference
from v20.recent import variants as recent
from v21.fatigue import variants as selective

REFERENCE='2a303b51da154dcca94b37bc4a93e14094e16881c75c2db1431546224cf276ac'
OPTIONS={'recent':(recent,'v20','recent','recent'),'flat':(recent,'v20','recent','flat'),
         'selective':(selective,'v21','fatigue','selective'),'context':(selective,'v21','fatigue','context')}

def verify_formula(version,family):
    recipe=ROOT/('results_'+version)/family/'choice.json'
    if not recipe.is_file():
        recipe=ROOT/version/'reference'/family/'choice.json'
    if digest(ROOT/version/(family+'.py'))!=json.loads(recipe.read_text())['sha256']:
        raise ValueError(f'Code and frozen {recipe} disagree')
    return recipe

def export(names):
    # V21 imports the prior clock and correction, so freeze both files even for a single export.
    verify_formula('v20','recent')
    b=Boundary('test',labels=False)
    base=b.predict(.25)[0]
    keys=pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
    ref=PackingReference(keys)
    np.testing.assert_array_equal(ref.positions,b.d.item)
    np.testing.assert_array_equal(ref.groups,b.d.group)
    np.testing.assert_array_equal(ref.order,np.arange(len(keys)))
    prior=ref.indices(base)
    if (ROOT/'results_v15/metric/submission/submission-top10.txt').is_file():
        prior_path=ROOT/'results_v15/metric/submission/submission-top10.txt'
        assert digest(prior_path)==REFERENCE
        np.testing.assert_array_equal(ref.verify(prior_path,base),prior)
    else:
        import hashlib
        from data.pack_submission import pack_submission
        assert hashlib.sha256(pack_submission(keys.assign(score=base)).encode('ascii')).hexdigest()==REFERENCE
    mix=verified_reference('blend99',ROOT,keys,ref,b.blend99)
    for name in names:
        predict,version,family,key=OPTIONS[name]
        dest=ROOT/('results_'+version)/family
        recipe=verify_formula(version,family)
        output=dest/name
        pred=predict(b,base)[key]
        assert pred.shape==base.shape and np.isfinite(pred).all()
        raw=export_files(ROOT/'data',output,pred,base,[name],digest(recipe),REFERENCE)
        packed=ref.verify(output/'submission-top10.txt',pred)
        summary={k.replace('v2_manifest_hash','choice_sha256').replace('v2','v15'):v for k,v in raw.items()}
        summary.update(vs_v15=diff(ref,prior,packed),vs_blend99=diff(ref,mix,packed),source='test-only',
                       n_changed_scores=int((pred!=base).sum()),n_queries_changed=int(np.logical_or.reduceat(pred!=base,b.starts).sum()))
        write(output/'export.json',summary)
        np.save(output/'scores.npy',pred)
        print(name,summary,flush=True)

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('names',choices=list(OPTIONS),nargs='+')
    export(args.parse_args().names)
