"""Combine the independent view-order signal and the within-ten title comparison."""
from v186.context import current,against,trial,ROOT,np,pd,write,digest,PreparedNDCG
from v180.context import ordered
from v187.permuted import changes as families
from v194.interval import timing
from v197.cache import codes
from v198.slate import rerank
OUT=ROOT/'results_v201/sequence'
NAMES=['follow','locked','converted']
SPEC=dict(primary='follow',anchor='V183 expensive',
    source={p:digest(ROOT/p) for p in ['v186/context.py','v194/interval.py','v187/units.py','v187/permuted.py','v198/slate.py','v180/context.py']},
    motivation='V194 following improved previous-view candidates and V198 reordered improved previously unseen twins. No shared direct intervention. Changes can interact at the cutoff.',
    rule='Add .18 to previously seen items following another item within 600s as in V194. Preserve that new top ten. Reorder inside it using V187 reordered (or measure, for a control). Control locked also freezes membership for the view-order bonus.',
    gate='Positive D0–2 aggregate, D3 (3/5 groups), D4, late, all, weighted late/all vs V183. Check actions and full and censored gap and late masks. Dates reused.')
def signals(b,a,x):
    seen=.18*(timing(b,a)['earlier']<=600.)
    options=families(b,a,x)
    assert not np.any((seen!=0)&(options['reordered']!=0))
    return seen,options['reordered'],options['measure']
def candidates(b,base,d):
    seen,discount,converted=d
    return dict(follow=rerank(b,base+seen,discount),locked=rerank(b,base,seen+discount),converted=rerank(b,base+seen,converted))
def continuous(b,base,d):
    seen,discount,_=d
    prior=base+seen
    return ordered(b,prior,rerank(b,prior,discount))
def check(b,s,version,path,key):
    frame=pd.read_csv(ROOT/f'results_v{version}/{path}/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    np.testing.assert_array_equal(m.per_query(s)[ok],frame.loc[m.group_ids[ok],key])
def score(b,a,z):
    base=current(b,a,z)[0]
    d=signals(b,a,codes()[b.d.rows])
    check(b,base+d[0],194,'interval','following')
    check(b,rerank(b,base,d[1]),198,'slate','reordered')
    result=candidates(b,base,d)
    def order(x):return np.lexsort((b.d.item,-x,b.d.group))
    np.testing.assert_array_equal(order(result['follow']),order(continuous(b,base,d)))
    return result
if __name__=='__main__':
    trial('v201/sequence.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
