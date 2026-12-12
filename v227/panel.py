"""Fixed per-search OOF values and pre-show exposure to the V225 price-per-GB rule.
Raw text and identifiers are held in memory only. No test ranking is read.
"""
from pathlib import Path
import json,re,hashlib,gc,resource
import numpy as np
import pandas as pd
from v223.audit import family,TOKEN,PATTERNS
from v223.measures import measure,GB,MULTIPLE
from v218.occupancy import visibility

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v227'
OUT.mkdir(exist_ok=True,parents=True)
REFS=['v209','v222','blend99']
DETAIL=[label for label,_ in PATTERNS]+['Other']
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def keys(part,k):
    return np.load(ROOT/f'cache/{k}_{part}.npy',mmap_mode='r')
def read(path):
    return pd.read_csv(ROOT/path,float_precision='round_trip').set_index('query_index')
def archived():
    f=read('results_v225/stack/per_query.csv.gz').rename(columns={'memory':'v225'})
    for k,path,label in [('v209','209/combined','joint'),('v222','222/vote','six')]:
        h=read(f'results_v{path}/per_query.csv.gz').loc[f.index]
        for field in ('day','n_contacts','blend99'):np.testing.assert_array_equal(f[field],h[field])
        f[k]=h[label]
    c=read('results_v21/audit/clusters.csv.gz').loc[f.index]
    np.testing.assert_array_equal(f.day,c.day)
    f['component']=c.component
    assert len(f)==31292 and f.index.is_unique
    return f

IPHONE=re.compile(r'iphone|айфон|ифон|айфoн|i ?ph[oо]n[eе]|а[ий] ?ф[оo]н|ай ?фон|и ?пхон|ай ?ф[оo]н')
APPLE=re.compile(r'apple|эппл|эпл|ipad|айпад|macbook|макбук|imac|аймак')
# Diagnostic only. Broad family names are not model inputs.
def broad(text):
    if IPHONE.search(text):return 'iPhone'
    if APPLE.search(text):return 'Apple_other'
    f=family(text)
    if f in ['Samsung','Xiaomi','Phones']:return f
    if f in ['PlayStation','Xbox','Switch','Steam Deck','VR','Consoles']:return 'Consoles'
    if f in ['Graphics','RAM','Storage']:return 'Components'
    if f in ['PC','Notebook','Tablets']:return 'Computers'
    return 'Other'
NAMES=['iPhone','Apple_other','Samsung','Xiaomi','Phones','Consoles','Components','Computers','Other']
def normalized(s):return ' '.join(TOKEN.findall(s.casefold().replace('ё','е')))

def gb_rows(part,day,g):
    # Recover only storage quantities. Price and other units never affect the GB cohort.
    n=len(day)
    units=np.zeros(n,'f4');stated=np.zeros(n,bool)
    if part=='train':
        for d in range(5):
            ix=np.flatnonzero(day==d)
            with np.load(ROOT/f'results_v223/measures/day{d}.npz') as data:z=data['parts']
            assert len(z)==len(ix)
            one=(z['kind'][:,1]==GB)&((z['flags'][:,1]&MULTIPLE)==0)
            units[ix[one]]=z['value'][one,1]
            stated[ix]=z['kind'][:,0]!=0
    return units,stated

def raw(part):
    g=keys(part,'g');day=keys(part,'day')
    st=np.r_[0,np.flatnonzero(np.diff(g))+1]
    np.testing.assert_array_equal(g[st],np.arange(len(st)))
    n=np.diff(np.r_[st,len(g)])
    x=keys(part,'X')
    p=x[:,1].astype(float)
    units,stated=gb_rows(part,day,g)
    first=np.zeros(len(g),bool);first[st]=True
    texts=[];orig=[];labels=[]
    titles=np.full(len(g),-1,dtype=np.int8)
    detail=np.full(len(g),-1,dtype=np.int8)
    items=np.zeros(len(g),dtype=np.uint64)
    for data in pd.read_csv(ROOT/f'data/{part}.csv.gz',dtype={'query':str,'title':str,'item_id':str},
                      usecols=['query','title','category','item_id'],chunksize=60000,keep_default_na=False):
        rows=data.index.to_numpy()
        q=data.loc[first[rows],'query'].map(normalized)
        texts.append(pd.util.hash_pandas_object(q,index=False).to_numpy())
        orig.extend(q.map(family).tolist())
        labels.extend(q.map(broad).tolist())
        if part=='test':
            for j,text,query,c in zip(rows,data.title,data['query'],data.category,strict=True):
                unit,v,flags=measure(text,int(c))
                if unit==GB and not (flags&MULTIPLE):
                    units[j]=v
                    stated[j]=measure(query,int(c))[0]!=0
        use=units[rows]>0
        where=rows[use]
        normalized_titles=data.loc[use,'title'].map(normalized)
        titles[where]=normalized_titles.map(lambda x:NAMES.index(broad(x))).to_numpy()
        detail[where]=normalized_titles.map(lambda x:DETAIL.index(family(x))).to_numpy()
        items[where]=pd.util.hash_pandas_object(data.loc[use,'item_id'],index=False).to_numpy()
    measure.cache_clear()
    assert len(orig)==len(st)
    ix=np.flatnonzero((units>0)&(p>0))
    c=pd.DataFrame(dict(g=g[ix],u=units[ix].astype(float),p=p[ix],unit=p[ix]/units[ix]))
    group=c.groupby('g',sort=False)
    use=(group.p.transform('size')>=3)&(group.u.transform('nunique')>=2)&(c.p<=group.p.transform('median'))
    use&=(c.p<.90*group.unit.transform('median')*c.u)&~stated[ix]
    ix=ix[use.to_numpy()]
    m=g[ix]
    exposure=np.bincount(m,minlength=len(st))
    assert np.all(titles[ix]>=0)
    if part=='train':
        for d in range(5):
            expect=json.loads((ROOT/f'results_v223/measures/coverage_{d}.json').read_text())['memory']
            count=exposure[day[st]==d]
            assert count.sum()==expect['rows'] and np.count_nonzero(count)==expect['queries']
    buckets=np.zeros((len(st),len(NAMES)),dtype=np.int16)
    np.add.at(buckets,(m,titles[ix]),1)
    np.testing.assert_array_equal(buckets.sum(1),exposure)
    winner=np.argmax(buckets,axis=1)
    cls=np.array(NAMES)[winner]
    cls[exposure==0]='None'
    cls[((buckets==buckets.max(1,keepdims=True)).sum(1)>1)&(exposure>0)]='Mixed'
    age=np.minimum.reduceat(np.where((x[:,9]>0)&np.isfinite(x[:,12]),x[:,12],np.inf),st)
    q=np.concatenate(texts)
    f=pd.DataFrame(dict(day=day[st],category=x[st,3].astype(int),phrase=q,query_family=orig,broad=labels,title_family=cls,
               exposed=exposure>0,bonus_count=exposure,bonus_fraction=exposure/n,age=age,
               size=n,known=x[st,5]>0,seen=np.maximum.reduceat(x[:,8],st)>0,
               pctr=np.maximum.reduceat(x[:,0],st),views=x[st,7]))
    fine=np.zeros((len(st),len(DETAIL)),dtype=np.int16)
    np.add.at(fine,(m,detail[ix]),1)
    np.testing.assert_array_equal(fine.sum(1),exposure)
    f['components']=(buckets[:,NAMES.index("Components")]>0)|(f.broad=='Components')
    f['consoles']=(buckets[:,NAMES.index("Consoles")]>0)|(f.broad=='Consoles')
    f['both_sectors']=f.components|f.consoles
    for name in ['Graphics','RAM','Storage','PlayStation','Xbox','Switch','Tablets']:
        f[name]=(fine[:,DETAIL.index(name)]>0)|(f.query_family==name)
    f['phone_query']=f.broad=='iPhone'
    f['phone_titles']=buckets[:,0]>0
    f['phone_either']=f.phone_query|f.phone_titles
    f['apple_either']=f.phone_either|(buckets[:,1]>0)|(f.broad=='Apple_other')
    f['smartphone_either']=f.phone_either|(buckets[:,2:5].sum(1)>0)|f.broad.isin(['Samsung','Xiaomi','Phones'])
    f['phone_all_titles']=f.exposed&(buckets[:,0]==exposure)
    f['brand_incidence']=np.select([~f.exposed,f.components,f.consoles,f.phone_either,f.apple_either,f.smartphone_either],
                    ['None','Components','Consoles','iPhone','Apple_other','Other_phones'],'GB_else')
    for d in np.unique(f.day):
        take=f.day==d
        counts=f.loc[take].groupby('phrase').day.transform('size').to_numpy()
        f.loc[take,'phrase_visibility']=visibility(take.sum())[counts-1]
    return f,(m.copy(),items[ix].copy())

def load():
    table=archived()
    train,edges=raw('train')
    train['eligible']=train.index.isin(table.index)
    np.testing.assert_array_equal(train.loc[table.index,'day'],table.day)
    for k in ['v225','v209','v222','blend99','inside','before','union','n_contacts','component','pooled_odds']:
        train[k]=table[k].reindex(train.index)
    q=train[train.eligible]
    assert np.all(q.loc[~q.exposed,'v225']==q.loc[~q.exposed,'v222'])
    assert np.all(q.loc[~q.exposed,'inside']==q.loc[~q.exposed,'v222'])
    print('OOF verified',len(q),q.exposed.sum(),'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    gc.collect()
    test,_=raw('test')
    print('Test context only',len(test),test.exposed.sum(),'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    assert len(test)==29368
    return train,test,edges
