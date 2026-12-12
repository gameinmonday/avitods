"""Detect changes to the same listing across dates with no label or current-day accumulation."""
from v151.context import ROOT,np,pd,write,trial,digest,against,current
from v9.history_shift import keys
OUT=ROOT/'results_v155/refresh'
HISTORY={'0':[],'1':[0],'2':[0,1],'3':[0,1,2],'4':[0,1,2],'test':[0,1,2,3,4]}
def book():
    # Matching is exact and target-free. Keep only the last unambiguous state on each date.
    item=keys('train')
    d=np.load(ROOT/'cache/day_train.npy',mmap_mode='r')
    title=np.load(ROOT/'nn_cache/train_title.npy',mmap_mode='r')
    x=np.load(ROOT/'cache/X_train.npy',mmap_mode='r')
    assert title.ndim==1
    rows=pd.DataFrame(dict(item=item,day=d,title=title,price=x[:,1],age=x[:,2]))
    print('rows',len(rows),'items',rows['item'].nunique(),flush=True)
    m=rows.groupby(['item','day'],sort=False).agg(title=('title','min'),tmax=('title','max'),price=('price','min'),pmax=('price','max'),age=('age','max')).reset_index()
    m=m[(m.title==m.tmax)&(m.price==m.pmax)&(m.price>0)].sort_values('day')
    OUT.mkdir(parents=True,exist_ok=True)
    for part in ['train','test']:
        if part=='train':
            ids=item;days=d;labels=title;a=x
        else:
            ids=keys('test');days=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
            labels=np.load(ROOT/'nn_cache/test_title.npy',mmap_mode='r')
            a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
        z=np.zeros(len(ids),np.uint8)
        info={}
        for day in np.unique(days):
            past=HISTORY[str(day) if part=='train' else 'test']
            if not past:continue
            h=m[m.day.isin(past)].drop_duplicates('item',keep='last').set_index('item')
            ix=np.flatnonzero(days==day)
            j=h.index.get_indexer(ids[ix])
            ii=ix[j>=0];jj=j[j>=0]
            age=a[ii,2];old=h.age.values[jj];hours=h.day.values[jj]
            mismatch=labels[ii]!=h.title.values[jj]
            old_price=h.price.values[jj];price=a[ii,1]
            change=(price>0)&(old_price!=price)
            refresh=(age+1.e-4<(old+day-hours-1))
            z[ii]=1+2*mismatch+4*change+8*refresh+16*(change&(price<old_price))
            info[str(day)]=dict(known=len(ii),edited=int(mismatch.sum()),repriced=int(change.sum()),refresh=int(refresh.sum()),
                               same_price_edit=int((mismatch&~change).sum()),same_title_refresh=int((~mismatch&refresh).sum()))
            print(part,day,info[str(day)],flush=True)
        np.save(OUT/f'{part}.npy',z)
        write(OUT/f'coverage_{part}.json',info)
if __name__=='__main__':book()
