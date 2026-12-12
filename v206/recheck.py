"""Recompute the selection receipt and score vector from the signed V201 precursor."""
import json
from types import SimpleNamespace as NS
from v206.decision import ROOT,OUT,KEY,choice,reference,filehash,vector_sha,np,correction,middle
from v206.interior import verify_sources
from v196.scarcity import changes
from v196.interior import edit
from v180.context import ordered
from evaluate import group_starts

def main():
    verify_sources()
    rec=json.loads((OUT/KEY/'export.json').read_text())
    recipe=choice()
    assert json.loads((OUT/'choice.json').read_text())==recipe
    assert filehash(OUT/'choice.json')==rec['choice_sha256']
    def arr(name):return np.load(ROOT/f'cache/{name}_test.npy',mmap_mode='r')
    a,g,item=map(arr,['X','g','item'])
    starts=group_starts(g)
    sizes=np.diff(np.r_[starts,len(a)])
    b=NS(starts=starts,sizes=sizes,d=NS(group=g,item=item))
    base=np.load(ROOT/'results_v201/decision/follow/scores.npy')
    assert vector_sha(base)==recipe['prior']
    values=middle(b,base,correction(b,a))
    expected=ordered(b,base,edit(b,base,changes(b,a))[KEY])
    np.testing.assert_array_equal(values,expected)
    np.testing.assert_array_equal(values,np.load(OUT/KEY/'scores.npy'))
    assert vector_sha(values)==rec['score_vector_sha256']==filehash(OUT/KEY/'scores.npy')
    verify_sources()
    print('V206 release and research orders, scores and frozen recipe agree',vector_sha(values),flush=True)

if __name__=='__main__':main()
