"""Partial-history sensitivity of the exploratory interior-only restriction."""
from v196.interior import changes,edit,OUT,NAMES,np,pd
from v200.evaluate import CUTS,sample,report

def factory(b,a,key,ix,small):
    cached={}
    for cut in CUTS:
        t=a[ix,:14].copy()
        t[(t[:,8]>0)&(t[:,10]<cut),8]=0
        cached[cut]=changes(small,t)
    return lambda v,cut:edit(small,v,cached[cut])

if __name__=='__main__':
    dest=OUT.parent/'interior_checks'
    dest.mkdir(exist_ok=True,parents=True)
    samples={};ids={}
    for key in ['gap','d3','d4']:
        samples[key],ids[key]=sample(key,factory,OUT,NAMES)
    for tag in ['gap','d3','d4','late']:
        res,rep=report(samples,ids,NAMES,['d3','d4'] if tag=='late' else [tag])
        t=pd.DataFrame(res)
        v=pd.DataFrame(rep)
        assert not t[['open_slots','contact_slots']].to_numpy().any()
        t.to_csv(dest/f'{tag}.csv',index=False)
        v.to_csv(dest/f'{tag}_masks.csv',index=False)
        print(tag,t[t.scenario=='test_mix'].to_string(index=False),v.assign(win=v.delta>0).groupby('model').win.sum().to_dict(),flush=True)
