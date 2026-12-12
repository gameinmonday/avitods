"""Validate the accelerated scorer on an earlier full V109 trial, including unchanged contacts."""
from v138.cache import trial,ROOT,np,pd,write
from v121.returning import changes,OUT as PREVIOUS,NAMES
OUT=ROOT/'results_v138/check'
SPEC=dict(anchor='V109',control='Exact independent replay of V121 including contact and open event contributions by day.')
def validate():
    def fn(b,a,z):return {k:z+x for k,x in changes(a).items()}
    trial('v138/check.py',SPEC,OUT,fn,NAMES)
    def load(folder):return pd.read_csv(folder/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').sort_index()
    old,new=map(load,[PREVIOUS,OUT])
    np.testing.assert_array_equal(old.index,new.index)
    for col in new:
        np.testing.assert_array_equal(old[col],new[col])
    def direct(folder):return pd.read_csv(folder/'actions.csv').set_index(['day','name']).sort_index().sort_index(axis=1)
    a,b=map(direct,[PREVIOUS,OUT])
    pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=2e-15,atol=2e-12)
    write(OUT/'audit.json',dict(eligible=len(new),matched_columns=list(new),direct_max_absolute_error=float(abs(a-b).max().max())))
if __name__=='__main__':validate()
