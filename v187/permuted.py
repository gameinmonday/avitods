"""Residual price disagreement after merging reordered titles and converted quantities."""
from v187.units import encode,flags,np,ROOT,OUT
from v186.context import trial,current,against,write,digest

NAMES=['measure','reordered','stems']
SPEC=dict(primary='measure',anchor='V183 expensive',
    sources={f:digest(ROOT/f) for f in ('v187/units.py','v187/early.py','v183/duplicate.py','v186/context.py')},
    hypothesis='Equivalent product titles may differ only in word order or unit spelling. Group them without erasing the quantities. Test the existing V183 high-price penalty only on new rows.',
    development='D0–2 only. Equal-price triples after unit normalization: 83 rows among top 16 with 0.61 gain vs 0.88 expected. Above-minimum rows in pairs or larger families: 233.29 vs 264.80, negative on each early day for both sizes. Same direction for reordered tokens and for a looser signature.',
    rule='At least three normalized tokens, two lexical. Require two or more different raw ordered token sequences with identical token multisets after unit conversion. Subtract 0.10 from unseen positive prices above family minimum, only when the V183 penalty is zero.',
    controls='reordered uses sorted words before unit conversion. stems also removes selected common words and shortens Russian words of at least seven letters to six.',
    gate='Positive early, D3 and three of its parts, D4, late, all and weighted late and all vs V183. Check direct contact utility separately. Reused dates.')
def changes(b,a,x):
    effect={}
    for k,d in flags(b,a,x):
        take=d['clean']&d['pricy']
        assert not (take&d['common']).any() and np.all(a[take,8]==0)
        effect[k]=-.10*take
    return dict(measure=effect['unit'],reordered=effect['bag'],stems=effect['core'])
class Trial:
    def __init__(self):self.codes=None
    def __call__(self,b,a,z):
        if self.codes is None:self.codes=encode([0,1,2,3,4])
        base=current(b,a,z)[0]
        d=changes(b,a,self.codes[b.d.rows])
        info={k:dict(rows=int((v!=0).sum()),queries=int(np.logical_or.reduceat(v!=0,b.starts).sum())) for k,v in d.items()}
        write(OUT/f'coverage_{b.d.name}.json',info)
        print(b.d.name,info,flush=True)
        return {k:base+v for k,v in d.items()}
if __name__=='__main__':
    trial('v187/permuted.py',SPEC,OUT,Trial(),NAMES)
    against(OUT,NAMES)
