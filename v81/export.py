"""Verify the unmodified V67 anchor and export the 48h variant with the official packer."""
from v79.export import load67, V67_PACKED, V67_SCORES, filehash,restore67
from v20.export import OPTIONS,export,verify_formula,KEYS,TYPES,PackingReference,diff
from v81.window import ROOT,OUT,changes,write,np,pd,json
MODEL='two_days'
def score(b,base):
    old=load67(b,base)
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    delta,full=changes(b.d.group,a)
    new=old+delta[MODEL]
    assert np.isfinite(new).all()
    keys=pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
    ref=PackingReference(keys)
    date=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    assert np.all(new[date>=10]==old[date>=10])
    before,after=ref.indices(old),ref.indices(new)
    changed=np.logical_or.reduceat(new!=old,b.starts)
    write(OUT/'vs_v67.json',dict(prior_packed_sha256=V67_PACKED,prior_scores_sha256=V67_SCORES,
           changed_scores=int(np.sum(new!=old)),affected_searches=int(changed.sum()),
           by_day={str(d):int((changed&(date[b.starts]==d)).sum()) for d in np.unique(date)},
           **diff(ref,before,after)))
    write(OUT/'vs_v79.json',dict(changed_scores=int(np.sum(new!=old+full)),**diff(ref,ref.indices(old+full),after)))
    return {MODEL:new}
def restore():
    restore67()
    verify_formula('v79','price_anchor')
    verify_formula('v81','window')
    OPTIONS[MODEL]=(score,'v81','window',MODEL)
def main():
    restore()
    export([MODEL])
    dest=OUT/MODEL
    path=dest/'export.json'
    report=json.loads(path.read_text())
    report.update(source='V67 plus price anchor from views strictly less than 48h old. Selected after comparison of three windows.',
        score_vector_sha256=filehash(dest/'scores.npy'),vs_v67=json.loads((OUT/'vs_v67.json').read_text()))
    assert filehash(dest/'submission-top10.txt')==report['packed_sha256']
    write(path,report)
    print(report['packed_sha256'],report['vs_v67'])
if __name__=='__main__':main()
