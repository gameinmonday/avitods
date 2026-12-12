"""Recompute both attention families, the price intervention and the contact protection."""
import json
from v267.team import OUT,NAMES,combine,np,pd,digest
from v254.masked import values
from v261.masked import values as teacher
from v263.masked import refreshed
from v250.masked import evaluate,CUTS
from v258.stack import shifts,devices,changes,read,predictions,ordered
from v233.base import CACHE as ORIGINAL, OUT as SOURCE


def factory(b,a,key,ix,small):
    p,demand=refreshed(b,a,key,ix,small)
    penalty=shifts(b,a,devices(b))['penalty'][ix]
    path=ORIGINAL/f'{key}_views.npy'
    assert digest(path)==json.loads((SOURCE/f'{key}_views.json').read_text())['sha256']
    mat=np.load(path,mmap_mode='r')
    nn=values(b,a,key,ix,small)
    aux=teacher(b,a,key,ix,small)
    counter=iter(enumerate(mat))
    def predict(s248,cut):
        i,s225=next(counter)
        assert cut==(CUTS[(i-1)%len(CUTS)] if i else 0)
        methods,match,_=predictions(small,s225,demand[cut],penalty,p[cut],ordered)
        np.testing.assert_array_equal(match,s248)
        return combine(small,methods['review'],nn[cut],aux[cut],p[cut])
    return predict


if __name__=='__main__':
    evaluate(OUT,NAMES,factory)
    for tag in ['d3','d4','late','gap']:
        for ext,col in [('', 'scenario'),('_masks','rep')]:
            t=pd.read_csv(OUT.parent/f'checks/{tag}{ext}.csv')
            r=pd.read_csv(OUT.parents[1]/f'results_v263/checks/{tag}{ext}.csv')
            ref=r[r.model=='allow'].set_index(col)
            for k in ['delta','weighted','contact_delta','open_delta']:
                t[k]-=t[col].map(ref[k])
            t[['model',col,'delta','weighted','contact_delta','open_delta']].to_csv(
                OUT.parent/f'checks/{tag}{ext}_vs_v263.csv',index=False)
