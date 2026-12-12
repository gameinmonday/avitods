"""Use product-head evidence from the rest of the page to qualify a grammatical accessory penalty."""
from v138.cache import trial,ROOT,np,pd,write,digest
OUT=ROOT/'results_v139/dominance'
NAMES=['share','price','both']
MORPH=ROOT/'results_v134/grammar'
SPEC=dict(primary='share',anchor='V109 veto',source=digest(ROOT/'v134/grammar.py'),role_inputs=digest(MORPH/'train.npy'),
   idea='V134 prepositional target mentions may be appropriate for queries about related products. Give the strongest adjustment when the page itself provides corroboration from direct product names or typical prices of the product.',
   rule='Use V134 strict, multiply by direct-head share divided by 0.50 clipped at one. The price control scales the strict penalty according to how cheap the listing is relative to the median of positive-price direct-head alternatives, from 0 at equal to 1 at 1/3. Third control takes the geometric mean of both scales. Previously viewed candidates retain V109.',
   gate='Early, D3 with >=3 folds, D4, late and full, reweighted late and full positive vs V109. Review contacts and stress. Uses earlier V134 analysis on the same five dates.')
def changes(b,a,role):
    head=role==1
    count=np.add.reduceat(head,b.starts,dtype=np.int64)
    rate=np.repeat(np.minimum(1.,2.*count/b.sizes),b.sizes)
    full=-.14*((role==2)&(a[:,8]==0)&(rate>0))
    mask=head&(a[:,1]>0)
    med=pd.Series(a[mask,1].astype(float)).groupby(b.d.group[mask]).median()
    ratio=np.zeros(len(a))
    take=np.flatnonzero((full<0)&(a[:,1]>0))
    typical=med.reindex(b.d.group[take]).to_numpy()
    ratio[take]=np.nan_to_num(np.log(typical/a[take,1])/np.log(3.)).clip(0.,1.)
    return dict(share=full*rate,price=full*ratio,both=full*np.sqrt(rate*ratio))
def scoring(b,a,z):
    role=np.load(MORPH/'train.npy',mmap_mode='r')[b.d.rows]
    delta=changes(b,a,role)
    write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int((x!=0).sum()),queries=int(np.logical_or.reduceat(x!=0,b.starts).sum())) for k,x in delta.items()})
    return {k:z+x for k,x in delta.items()}
if __name__=='__main__':trial('v139/dominance.py',SPEC,OUT,scoring,NAMES)
