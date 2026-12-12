"""Partition late validation and test by exact phrase and past listing exposure; only aggregates are exported."""
import numpy as np
import pandas as pd
from v19.bench import ROOT,write
from v67.stress import original,compare
from v9.history_shift import keys
from evaluate import group_starts
OUT=ROOT/'results_v96/novelty'
def load(block,part):
    return np.load(ROOT/f'cache/{block}_{part}.npy',mmap_mode='r')
def query(part):
    return np.load(ROOT/f'nn_cache/{part}_query.npy',mmap_mode='r')
def partition(part):
    groups=load('g',part)
    st=group_starts(groups)
    end=np.diff(np.r_[st,len(groups)])
    days=load('day',part)[st]
    days0=load('day','train')
    mask=(days0<=2) if part=='train' else np.ones(len(days0),bool)
    phrase=query(part)[st];old=np.unique(query('train')[mask])
    known=np.isin(phrase,old)
    prior=np.unique(keys('train')[mask])
    seen=np.isin(keys(part),prior)
    n=np.add.reduceat(seen,st,dtype=np.int32)
    coverage=n/end
    x=pd.DataFrame(dict(query_index=groups[st],day=days,phrase=np.where(known,'known','new'),
        inventory=np.select([coverage==0,coverage<.25],['none','some'],default='quarter+')))
    return x.loc[x.day>=3].copy()
def main():
    v=partition('train');t=partition('test')
    s=pd.read_csv(ROOT/'results_v81/window/per_query.csv.gz',float_precision='round_trip')
    ids=original()[['day','query_index','component']]
    merged=s.merge(ids,how='left',on=['day','query_index'],validate='one_to_one')
    scored=v.merge(merged,on=['day','query_index'],validate='one_to_one')
    assert len(scored)==12335 and scored.component.notna().all() and len(t)==29368
    out=[];support=[]
    for cols in (['phrase'],['inventory'],['phrase','inventory']):
        for key,block in scored.groupby(cols):
            if not isinstance(key,tuple):key=(key,)
            label='/'.join(key)
            def share(x):
                return np.logical_and.reduce([x[c]==k for c,k in zip(cols,key)]).mean()
            support.append(dict(segment=label,n_eligible=len(block),all_late_share=share(v),test_share=share(t)))
            out.extend(compare(block,label,'late',['two_days'],['v3','blend99','v67']))
    OUT.mkdir(parents=True,exist_ok=True)
    a=pd.DataFrame(out);a.to_csv(OUT/'summary.csv',index=False)
    b=pd.DataFrame(support);b.to_csv(OUT/'coverage.csv',index=False)
    write(OUT/'spec.json',dict(history='For validation days 3 and 4 compare with train days 0 through 2. For test compare with train days 0 through 4.',phrase='Exact search text vocabulary, including empty field, from nn.prepare_tokens.',inventory='Fraction of slate items that appeared in the relevant archive: zero, positive but less than 25%, at least 25%.',limitations='The validation dates were reused, and the training and test archives differ in coverage. Segment shares on late data and test use all slates. NDCGs and cluster intervals use eligible validation slates only.'))
    print(b.round(4).to_string(index=False))
    print(a[a.ref=='blend99'][['scenario','n','delta','low95','high95']].round(6).to_string(index=False))
if __name__=='__main__':main()
