"""Experimental V187 TXT from an existing, verified V183 build directory."""
from argparse import ArgumentParser
import hashlib,json
from types import SimpleNamespace as NS
from pathlib import Path
from v187.permuted import changes,encode,ROOT,np
from v183.duplicate import shifts,WORDS
from v180.context import ordered
from v178.decision import pd,KEYS,TYPES,PackingReference,vector_sha,reference,diff,write
from data.pack_submission import pack_submission
def main():
    parser=ArgumentParser()
    parser.add_argument('--build',type=Path,default=ROOT)
    parser.add_argument('--v171',type=Path,help='Separate V171 build directory')
    parser.add_argument('--v178',type=Path,help='Separate V178 build directory')
    args=parser.parse_args()
    build=args.build.resolve()
    out=build/'results_v187/decision'
    def arr(name):return np.load(ROOT/f'cache/{name}_test.npy')
    def score(n,k):
        obj=json.loads(reference(n,'decision/'+k+'/export.json').read_text())
        folder={171:args.v171,178:args.v178}.get(n) or build
        x=np.load(folder/f'results_v{n}/decision/{k}/scores.npy')
        assert vector_sha(x)==obj['score_vector_sha256']
        return x
    scale=score(171,'specific');prior=score(178,'veto');base=score(183,'expensive')
    a=arr('X')
    keys=pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
    ref=PackingReference(keys)
    np.testing.assert_array_equal(ref.order,np.arange(len(a)))
    np.testing.assert_array_equal(arr('item'),ref.positions)
    np.testing.assert_array_equal(arr('g'),ref.groups)
    b=NS(d=NS(name='test',rows=np.arange(len(a)),item=ref.positions,group=ref.groups),
         starts=np.r_[0,np.cumsum(ref.sizes)[:-1]],sizes=ref.sizes)
    orig=np.load(WORDS/'signatures_test.npy')[:,0]
    prev=shifts(b,a,orig)['expensive']
    continuous=ordered(b,scale,prior)+prev
    order=lambda v: np.lexsort((ref.positions,-v,ref.groups))
    np.testing.assert_array_equal(order(continuous),order(base))
    top=ref.indices(base)
    for k,d in changes(b,a,encode(np.unique(arr('day')),part='test')).items():
        assert not np.any((prev!=0)&(d!=0))
        pred=continuous+d
        assert np.isfinite(pred).all()
        dest=out/k
        dest.mkdir(exist_ok=True,parents=True)
        p=dest/'submission-top10.txt'
        p.write_bytes(pack_submission(keys.assign(score=pred)).encode('ascii'))
        other=ref.verify(p,pred)
        info=dict(experimental=True,model=k,rows=len(pred),queries=len(b.sizes),top_indices=len(other),bytes=p.stat().st_size,
              packed_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),prior_scores_sha256=vector_sha(base),
              vs_v183=diff(ref,top,other))
        write(dest/'export.json',info)
        print(k,info,flush=True)
if __name__=='__main__':main()
