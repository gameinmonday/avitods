"""Read only the four original historical fields needed for V156. Masked views handled separately."""
import hashlib
from v156.reprice import ROOT,np,write,changes,HISTORY,PREV
import pandas as pd
from pathlib import Path
OUT=ROOT/'results_v156/archive'
def raw(path,columns=('item_id','day','title','price')):
    frames=[]
    for frame in pd.read_csv(path,usecols=list(columns),dtype={'item_id':str,'title':str,'day':np.int16},chunksize=120000,keep_default_na=False,na_values={'price':['','null','nan','NaN']}):
        frame['price']=frame['price'].astype(np.float32)
        for c in ['item_id','title']:frame[c]=pd.util.hash_pandas_object(frame[c],index=False).to_numpy()
        frames.append(frame)
    return pd.concat(frames,ignore_index=True)
def observations(train):
    data=train.groupby(['day','item_id'],sort=False).agg(title=('title','min'),hi=('title','max'),price=('price','min'),top=('price','max')).reset_index()
    ok=(data.title==data.hi)&(data.price==data.top)&(data.price>0)
    return data[ok][['day','item_id','title','price']].sort_values('day',kind='stable')
def encode(book,frame,past):
    mask=book.day.isin(past)
    archive=book[mask].drop_duplicates('item_id',keep='last').set_index('item_id')
    assert len(past)==0 or frame.day.min()>max(past)
    lookup=archive.index.get_indexer(frame.item_id)
    k=np.flatnonzero(lookup>=0)
    z=np.zeros(len(frame),np.uint8)
    h=archive.iloc[lookup[k]]
    diff=h.title.to_numpy()!=frame.title.to_numpy()[k]
    p=frame.price.to_numpy()[k];q=h.price.to_numpy()
    update=(p>0)&(q!=p)
    z[k]=1+2*diff+4*update+16*(update&(p<q))
    return z
def test():
    return encode(observations(raw(ROOT/'data/train.csv.gz')),raw(ROOT/'data/test.csv.gz'),HISTORY['test'])
def audit():
    train=raw(ROOT/'data/train.csv.gz')
    book=observations(train)
    info={}
    for part in ['train','test']:
        frame=train if part=='train' else raw(ROOT/'data/test.csv.gz')
        day=frame.day.to_numpy()
        z=np.zeros(len(frame),np.uint8)
        if part=='train':
            for d in np.unique(day):
                mask=day==d
                z[mask]=encode(book,frame[mask],HISTORY[str(d)])
        else:z=encode(book,frame,HISTORY['test'])
        x=np.load(ROOT/f'cache/X_{part}.npy',mmap_mode='r')
        np.testing.assert_array_equal(frame.price.to_numpy(),x[:,1])
        np.testing.assert_array_equal(z,np.load(PREV/f'{part}.npy',mmap_mode='r'))
        delta=changes(x,z)['reduce']
        sub=dict(rows=len(z),flags=hashlib.sha256(z.tobytes()).hexdigest(),delta=hashlib.sha256(delta.tobytes()).hexdigest(),changed=int((delta!=0).sum()))
        info[part]=sub
        print(part,sub,flush=True)
    write(OUT/'verification.json',info)
if __name__=='__main__':audit()
