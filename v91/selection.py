"""Choose V89 price pools using pre-show budget availability for the entire search."""
from v82.protect import against,compare,pd,write,np,ROOT,json
from v19.bench import details,digest
from evaluate import group_starts
OUT=ROOT/'results_v91/budget'
NAMES=['budget','missing','variety']
SPEC={'primary':'budget','motivation':'V89 as a separate DeepSets specialist improved on all days, but the 50-50 mixture lost on the first three. Test a defined population for which relative prices might actually matter.',
 'rule':'Use the V89 half-blend across a whole search only if at least half its offers have a usable positive category price history based on at least three prior views. Otherwise keep V81.',
 'controls':'Complement of the primary rule. Separately require at least two distinct log price levels of width ln(1.6) each with at least three offers. No fitted coefficients or target lookups to select a variant.',
 'inference':'This is a whole-query switch between existing frozen OOF rankings. Their per-query NDCGs can be selected exactly without rescoring individual items.',
 'gate':'Positive early, D3 3/5 parts, D4 and positive aggregate and late weighted and unweighted versus V81. Stress for release.'}
def choices(a,g):
    st=group_starts(g);n=np.diff(np.r_[st,len(g)])
    usable=(a[:,9]>=3)&(a[:,13]>0)&np.isfinite(a[:,13])
    budget=2*np.add.reduceat(usable,st,dtype=int)>=n
    price=np.nan_to_num(a[:,1])
    level=np.floor(np.log(np.maximum(1.,price))/np.log(1.6)).astype(np.int64)
    key=(np.repeat(np.arange(len(n),dtype=np.int64),n)<<16)+level
    buckets,counts=np.unique(key[price>0],return_counts=True)
    dense=np.bincount(buckets[counts>=3]>>16,minlength=len(n))
    return g[st],dict(budget=budget,missing=~budget,variety=dense>=2)
def main():
    spec=dict(SPEC,sha256=digest(ROOT/'v91/selection.py'))
    if (OUT/'choice.json').exists():assert json.loads((OUT/'choice.json').read_text())==spec
    write(OUT/'choice.json',spec)
    profile={}
    for part in ('test','train'):
        a,g=[np.load(ROOT/f'cache/{k}_{part}.npy',mmap_mode='r') for k in ('X','g')]
        idx,masks=choices(a,g)
        profile[part]=dict(queries=len(idx),**{k:int(m.sum()) for k,m in masks.items()})
    write(OUT/'coverage.json',profile)
    parent=pd.read_csv(ROOT/'results_v89/peer/per_query.csv.gz',float_precision='round_trip')
    ix=np.searchsorted(idx,parent.query_index)
    np.testing.assert_array_equal(idx[ix],parent.query_index)
    df=parent.drop(columns=['original_net','price_net','ballot','peer','replace'])
    for name,mask in masks.items():
        df[name]=np.where(mask[ix],parent.peer,parent.v81)
        write(OUT/f'{name}.json',details(df.rename(columns={name:'candidate'})))
    np.testing.assert_allclose(df.budget+df.missing,parent.peer+parent.v81,atol=0,rtol=0)
    df.to_csv(OUT/'per_query.csv.gz',index=False,float_format='%.17g')
    compare(OUT,NAMES)
    against(OUT,NAMES)
if __name__=='__main__':main()
