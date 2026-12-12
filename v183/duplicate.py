"""A fixed, same-slate penalty for a family of three or more identical offers at a single price."""
from v180.context import ROOT,current,np,pd,trial,against,digest,write
from v183.early import OUT,WORDS
NAMES=['copies','expensive','older']
SPEC=dict(primary='copies',anchor='V178 veto',sources={p:digest(ROOT/p) for p in ['v41/template.py','v180/context.py','v183/early.py']},
    development='Only D0–2. For three or more same exact title rows at one common price, unviewed normalized gain among the top 16 under V178 was 15.51 vs 37.71 expected. For above-minimum offers in this family it was 252.64 vs 284.68, and for offers excluding the freshest 297.96 vs 328.14. All three effects negative on each early day. Exploratory comparisons.',
    rule='Unseen rows. V41 exact normalized long titles with at least 3 occurrences in this slate. If the entire family is quoted at the same price, reduce by .40. Controls add a penalty of .10 on rows above the minimum with varied prices, or spare the newest item at a common price.',
    gate='Early, D3 with 3/5 groups, D4, late, all, weighted late/all vs V178 positive. Check contact contribution, partial history and gap. Historical dates reused.')
def shifts(b,a,x):
    df=pd.DataFrame(dict(g=b.d.group,x=x,age=a[:,2],p=a[:,1]))
    g=df.groupby(['g','x'],sort=False)
    low=g.p.transform('min').to_numpy()
    high=g.p.transform('max').to_numpy()
    new=g.age.transform('min').to_numpy()
    valid=(g.p.transform('size').to_numpy()>=3)&(x!=0)&(a[:,8]==0)
    copies=-.40*(valid&(low==high))
    return dict(copies=copies,expensive=copies-.10*(valid&(a[:,1]>low)),older=copies*(a[:,2]>new))
def predict(b,a,z):
    base=current(b,a,z)[0]
    x=np.load(WORDS/'signatures_train.npy',mmap_mode='r')[b.d.rows,0]
    d=shifts(b,a,x)
    write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int((v!=0).sum()),queries=int(np.logical_or.reduceat(v!=0,b.starts).sum())) for k,v in d.items()})
    return {k:base+v for k,v in d.items()}
if __name__=='__main__':
    trial('v183/duplicate.py',SPEC,OUT,predict,NAMES)
    against(OUT,NAMES)
