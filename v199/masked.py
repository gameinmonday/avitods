"""Paired V199 vs V198 under identical incomplete histories and historical D0→4 transfer."""
import sys
from v199.middle import OUT,NAMES,terms,rerank,codes,PREVIOUS,np,pd,ROOT
from v200.evaluate import CUTS,sample,report
from v187.permuted import changes
def pipeline(b,a,key,ix,small):
    x=codes()[small.d.rows]
    effects={}
    for cut in CUTS:
        v=a[ix].copy()
        v[(v[:,8]>0)&(v[:,10]<cut),8]=0
        prior,d=terms(small,v,x)
        effects[cut]={k:prior+t for k,t in d.items()}
    return lambda base,h:{k:rerank(small,base,t) for k,t in effects[h].items()}
def previous(b,a,key,ix,small):
    x=codes()[small.d.rows]
    effects={}
    for cut in CUTS:
        v=a[ix].copy()
        v[(v[:,8]>0)&(v[:,10]<cut),8]=0
        effects[cut]=changes(small,v,x)['reordered']
    return lambda base,h:{'reordered':rerank(small,base,effects[h])}
def evaluate(keys):
    dest=OUT.parent/'checks'
    dest.mkdir(exist_ok=True,parents=True)
    draws={};ids={}
    for key in keys:
        d,i=sample(key,pipeline,OUT,NAMES)
        raw,idx=sample(key,previous,PREVIOUS,['reordered'])
        pd.testing.assert_frame_equal(idx,i)
        np.testing.assert_array_equal(raw['v183'],d['v183'])
        for k in NAMES:np.testing.assert_array_equal(raw['reordered'][:,:,2:],d[k][:,:,2:])
        draws[key]=dict(d,v183=raw['reordered'])
        ids[key]=i
    def save(table,path):pd.DataFrame(table).rename(columns={'v183':'v198'}).to_csv(dest/path,index=False)
    for tag in [*keys, *(['late'] if 'd3' in keys and 'd4' in keys else [])]:
        res,rep=report(draws,ids,NAMES,['d3','d4'] if tag=='late' else [tag])
        save(res,f'{tag}.csv')
        save(rep,f'{tag}_masks.csv')
        t=pd.DataFrame(res).rename(columns={'v183':'v198'})
        v=pd.DataFrame(rep)
        print(tag,t[t.scenario=='test_mix'].to_string(index=False),v.assign(win=v.delta>0).groupby('model').win.sum().to_dict(),flush=True)
if __name__=='__main__':evaluate(sys.argv[1:] or ['gap','d3','d4'])
