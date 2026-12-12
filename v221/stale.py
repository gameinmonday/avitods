"""Sensitivity of V3 itself to stale profiles. Artificial interventions, not estimated test scores."""
from pathlib import Path
import tempfile,shutil,os,sys,json,subprocess
import numpy as np,pandas as pd
from all_days import fold_runner as fold
from v19.bench import ROOT,write,digest
from evaluate import group_starts
OUT=ROOT/'results_v221/refits'
CACHE=Path(os.environ.get('AVITO_STALE_CACHE','/dev/shm/avito221'))
PAST=Path(os.environ.get('AVITO_GAP_DIR','/tmp/gap98'))
ASSET=ROOT/'v2/models/navec_hudlit.tar'
SOURCE=Path(os.environ.get('AVITO_PINNED_REPO',str(ROOT.parent/'search-ranking-hackathon')))
VARS=['user_history_present','user_views_7d','user_item_views_7d','user_logcat_views_7d','user_item_hours_since_view','user_logcat_view_share_7d','user_logcat_hours_since_view','user_logcat_median_view_price_7d','price_vs_user_logcat_median_7d']
SCENARIOS=['drop_item','aged','empty','adapted']
def transform(src,dest,mode,seed,train=False):
    df=pd.read_csv(src,dtype=str,na_filter=False,keep_default_na=False)
    assert ('target' in df)==train
    g=pd.factorize(df.search_id,sort=False)[0]
    assert (np.diff(g)>=0).all()
    ids=group_starts(g)
    ht=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    gt=np.load(ROOT/'cache/g_test.npy',mmap_mode='r')
    shares=np.bincount(ht[group_starts(gt)]-8,minlength=5).astype(float)
    shifts=np.random.default_rng(seed).choice(np.arange(5)*24,size=len(ids),p=shares/shares.sum())
    hours=shifts[g]
    a=df[VARS].replace('',np.nan).to_numpy(dtype=float)
    before=a.copy()
    if mode=='empty':
        a[:,:4]=0
        a[:,4:]=np.nan
    elif mode=='drop_item':
        hide=(a[:,2]>0)&(a[:,4]<hours)
        a[hide,2]=0.;a[hide,4]=np.nan
    elif mode=='aged':
        # Move the observation instant back in 24 h increments. With raw view
        # logs unavailable, reduce counts proportionately. Discard out-of-window
        # last views and item views inconsistent with the known listing age.
        move=hours>0
        frac=1.-hours/168.
        a[:,1]=np.rint(a[:,1]*frac)
        a[move,6]+=hours[move]
        a[move,4]+=hours[move]
        stale=move&(a[:,6]>168)
        a[stale,3]=0.;a[stale,6:]=np.nan
        a[:,3]=np.maximum(a[:,3]>0,np.rint(a[:,3]*frac))
        age=df.item_age_days.to_numpy(dtype=float)*24
        drop=move&((a[:,4]>age)|(a[:,4]>168)|stale)
        a[drop,2]=0.;a[drop,4]=np.nan
        a[:,2]=np.minimum(a[:,3],np.maximum(a[:,2]>0,np.rint(a[:,2]*frac)))
        a[a[:,2]==0,4]=np.nan
        # Each total is shared across the display.
        a[:,1]=np.repeat(np.maximum.reduceat(np.maximum(a[:,1],a[:,3]),ids),np.diff(np.r_[ids,len(a)]))
        a[:,0]=(a[:,1]>0)
        a[:,5]=np.where(a[:,1]>0,a[:,3]/np.maximum(1.,a[:,1]),np.nan)
        a[~move]=before[~move]
    else:raise ValueError(mode)
    for i,name in enumerate(VARS):
        change=~((a[:,i]==before[:,i])|(np.isnan(a[:,i])&np.isnan(before[:,i])))
        vals=a[change,i]
        df.loc[change,name]=[str(float(v)) if np.isfinite(v) else '' for v in vals]
    df.to_csv(dest,index=False,compression={'method':'gzip','compresslevel':1})
    return dict(seed=seed,mode=mode,groups=len(ids),rows=len(a),n_shift=np.bincount(shifts//24).tolist(),profiles=int((a[ids,0]>0).sum()),item=int((a[:,2]>0).sum()),category=int((a[:,3]>0).sum()))
def run(key):
    rec=OUT/f'{key}.json'
    if rec.exists():
        info=json.loads(rec.read_text())
        assert info['source']==digest(Path(__file__)) and info['scores']==digest(CACHE/f'{key}.npy')
        return
    with tempfile.TemporaryDirectory(dir=CACHE,prefix=key+'_') as tmp:
        path=Path(tmp)
        fold.init(path,SOURCE,ASSET)
        data=path/'data';data.mkdir(exist_ok=True)
        for k in ('sample_submission.csv','train.csv.gz'):
            if k=='train.csv.gz' and key=='adapted':continue
            (data/k).symlink_to((PAST/'data'/k).resolve(strict=True))
        train=None
        if key=='adapted':train=transform(PAST/'data/train.csv.gz',data/'train.csv.gz','aged',221001,True)
        mode=key if key!='adapted' else 'aged'
        meta=transform(PAST/'data/test.csv.gz',data/'test.csv.gz',mode,221101)
        fold.check_data(path)
        print('scenario',key,meta,train,flush=True)
        for name,cmd in fold.STEPS:fold.step(path,name,cmd)
        pred=np.load(path/'v3/final_test.npy')
        x=np.load(path/'cache/X_test.npy',mmap_mode='r')
        assert len(pred)==len(x)==646811 and np.isfinite(pred).all()
        raw=np.load(PAST/'cache/X_test.npy',mmap_mode='r')
        np.testing.assert_array_equal(raw[:,:6],x[:,:6])
        for f in ('g','day','item'):np.testing.assert_array_equal(np.load(PAST/f'cache/{f}_test.npy'),np.load(path/f'cache/{f}_test.npy'))
        np.save(CACHE/f'{key}.npy',pred)
        np.save(CACHE/f'{key}_x.npy',x[:,6:15])
        if key=='adapted':assert digest(CACHE/f'{key}_x.npy')==digest(CACHE/'aged_x.npy')
        write(rec,dict(tag=key,source=digest(Path(__file__)),pin=fold.PIN,metadata=meta,train=train,scores=digest(CACHE/f'{key}.npy'),profile=digest(CACHE/f'{key}_x.npy')))
        print('verified',key,len(pred),flush=True)
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,parents=True,mode=0o700)
    for s in sys.argv[1:] or SCENARIOS:run(s)
