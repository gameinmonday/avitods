"""Does a contact vote on the top ten help on the V183 family score?"""
from v180.context import current,against,trial,ROOT,np,pd,write,digest,heads,edge,PreparedNDCG
from v183.duplicate import shifts,WORDS,OUT as V183
OUT=ROOT/'results_v184/both'
NAMES=['border','veto','protect']
SPEC=dict(primary='veto',anchor='V178 veto',sources={f:digest(ROOT/f) for f in ('v180/context.py','v183/duplicate.py','v178/edge.py')},
    motivation='Expensive in V183 is the only candidate with a gain on all five days, but displaces two contacts from the top ten on the pooled sample. Re-use the V178 vote for the new adjustment as well.',
    rule='After V178, use V183 expensive for in-set order. A change of membership requires at least one network anticipating no loss in summed contact probability. The stricter controls require two or three votes.',
    gate='Positive early, D3 with 3 parts, D4, late, all, weighted all and late vs V178. Inspect direct contact utility, gap and stress. Dates reused.')
def score(b,a,z):
    base=current(b,a,z)[0]
    x=np.load(WORDS/'signatures_train.npy',mmap_mode='r')[b.d.rows,0]
    raw=base+shifts(b,a,x)['expensive']
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    old=pd.read_csv(V183/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(m.per_query(raw)[ok],old.loc[m.group_ids[ok],'expensive'])
    return edge(b,a,base,raw,heads(b))
if __name__=='__main__':
    trial('v184/both.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
