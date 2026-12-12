"""Recompute sampled query graphs by dense matrix products and the Python parser."""
from collections import Counter
from v209.verify import parse,variables,raw_batches
from v219.prepare import ROOT,OUT,np,pd,check,cache,load,KINDS,FLAGS,json

def matrix(titles,age,price,loc,coef):
    n=len(age)
    tokens=parse(titles,(price>0)&(price<1.e12))
    i,j=np.triu_indices(n,1)
    active=(tokens[0][i,0]>0)&(tokens[0][j,0]>0)&(loc[i]==loc[j])
    i=i[active];j=j[active]
    f=variables(tokens,i,j,price)
    logits=f@coef[:-1]+coef[-1]
    code=np.clip(np.floor(20*(logits+3)+.5),0,255)
    dt=np.abs(age[i]-age[j])*np.float32(86400.)
    def link(vector):
        a=np.zeros((n,n),bool)
        a[i[vector],j[vector]]=True
        return a|a.T
    burst=link((dt>0)&(dt<=40))
    trusted=link((code>=90)|((code>=60)&(f[:,28]==1)))
    weak=link(code>=60)
    strong=link(code>=90)
    daily=trusted&link((dt>90)&(dt<=86400))
    distant=trusted&link(dt>86400)
    network=daily|burst
    adj=dict(burst=burst,longgap=distant,near_fan=daily&(weak@burst),narrow=burst&(weak@weak),
             far_fold=distant&(weak@daily),chain=(network@network)&~network&~np.eye(n,dtype=bool),
             faint=weak&~trusted&link(dt>90)&(weak@network))
    flags=dict(any=np.ones((n,n),bool),high=strong,cheaper=price[:,None]>price[None,:])
    return {(k,f):(v&m).any(1) for k,v in adj.items() for f,m in flags.items()}|{(k,'many'):v.sum(1)>=2 for k,v in adj.items()}

def main():
    check()
    coefs=pd.read_csv(ROOT/'results_v204/coefs.csv',float_precision='round_trip').to_numpy()
    models=load('train')
    gap=load('gap')
    counts=Counter()
    for sl,st,row,d,frame in raw_batches('train'):
        groups=cache('g')[sl][st[:-1]]
        origin=int((cache('day')[:sl.start]==4).sum())
        # Fixed modular sample plus a few extra slates with rare motifs.
        present=np.logical_or.reduceat(models[sl,KINDS.index('near_fan')]!=0,st[:-1])
        for r in np.flatnonzero((groups%97==41)|(present&(groups%7==3))):
            start,end=st[r:r+2]
            ix=slice(start,end)
            g=groups[r]
            day=d[start]
            titles=frame.title.to_numpy()[ix]
            age,price,loc=(frame[col].to_numpy(dtype=np.float32)[ix] for col in ['item_age_days','price','location_id'])
            cases=[('usual',int(g%2 if day==0 else min(day+1,4)),models[sl][ix])]
            if day==4:
                j=origin+int((d[:start]==4).sum())
                cases.append(('gap',2,gap[j:j+end-start]))
            for tag,k,reference in cases:
                m=matrix(titles,age,price,loc,coefs[k])
                for (key,flag),x in m.items():
                    expected=(reference[:,KINDS.index(key)]&(1<<FLAGS.index(flag)))!=0
                    np.testing.assert_array_equal(x,expected)
                    if flag=='any':counts[key]+=int(x.sum())
                counts[tag+'_queries']+=1
                counts[tag+'_rows']+=int(end-start)
    result=dict(sample=dict(counts),matches=True,checks_per_row=28)
    print(result,flush=True)
    (OUT/'verification.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
