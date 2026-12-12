"""Refit the original immutable V3 on earlier dates. The scoring CSV never contains target."""
import argparse,csv,gzip,json,os,shutil,tempfile,hashlib
from pathlib import Path
import numpy as np
from all_days import fold_runner as fold
from v19.bench import ROOT,write,digest
CACHE=Path(os.environ.get('AVITO_FOLDS','/dev/shm/avito213'))
OUT=ROOT/'results_v213/refits'
# (number of initial complete days used in training, single validation date)
FOLDS=[(1,2),(1,3),(2,3),(2,4),(3,4)]
def split(home,h,day):
    assert day-h>=1
    data=home/'data'
    data.mkdir(exist_ok=True,parents=True)
    training=0;valid=0
    with gzip.open(ROOT/'data/train.csv.gz','rt',encoding='utf-8',newline='') as f, gzip.open(data/'train.csv.gz','wt',encoding='utf-8',newline='',compresslevel=1) as train,gzip.open(data/'test.csv.gz','wt',encoding='utf-8',newline='',compresslevel=1) as test,(data/'sample_submission.csv').open('w',newline='') as sample:
        reader=csv.reader(f)
        head=next(reader)
        assert head[-1]=='target' and head[:2]==['search_id','item_id']
        ix=head.index('day')
        tr,te,sm=[csv.writer(fp,lineterminator='\n') for fp in (train,test,sample)]
        tr.writerow(head);te.writerow(head[:-1]);sm.writerow(['search_id','item_id','score'])
        for row in reader:
            d=int(row[ix])
            if d<h:
                tr.writerow(row)
                training+=1
            elif d==day:
                te.writerow(row[:-1])
                sm.writerow([*row[:2],0])
                valid+=1
    raw=np.load(ROOT/'cache/day_train.npy',mmap_mode='r')
    assert (raw<h).sum()==training and (raw==day).sum()==valid
    print('split',h,day,training,valid,flush=True)
    return dict(train_days=list(range(h)),day=day,embargo=list(range(h,day)),training=training,valid=valid)
def run(h,day,src,asset):
    CACHE.mkdir(exist_ok=True,mode=0o700,parents=True)
    label=f'd{h}_to_{day}'
    dest=CACHE/f'{label}.npy'
    receipt=OUT/f'{label}.json'
    if dest.exists() and receipt.exists():
        info=json.loads(receipt.read_text())
        assert digest(dest)==info['sha256'] and info['fold_code']==digest(Path(__file__))
        return
    with tempfile.TemporaryDirectory(prefix=label+'_',dir=CACHE) as tmp:
        path=Path(tmp)
        fold.init(path,src,asset)
        info=split(path,h,day)
        fold.check_data(path)
        for name,cmd in fold.STEPS:fold.step(path,name,cmd)
        s=np.load(path/'v3/final_test.npy')
        assert len(s)==info['valid'] and np.isfinite(s).all()
        raw=np.load(ROOT/'cache/day_train.npy',mmap_mode='r')==day
        for key in ('X','item','day'):
            test=np.load(path/f'cache/{key}_test.npy',mmap_mode='r')
            original=np.load(ROOT/f'cache/{key}_train.npy',mmap_mode='r')[raw]
            # Exact matching of IDs and the raw columns, allowing no changes to local order.
            assert test.shape==original.shape
            if key=='X':test=test[:,:15];original=original[:,:15]
            np.testing.assert_array_equal(test,original)
        g=np.load(ROOT/'cache/g_train.npy',mmap_mode='r')[raw]
        np.testing.assert_array_equal(np.unique(g,return_inverse=True)[1],np.load(path/'cache/g_test.npy'))
        np.save(dest,s)
        info.update(pin=fold.PIN,sha256=digest(dest),fold_code=digest(Path(__file__)),stages=[x for x,c in fold.STEPS],
                    calendar_gap=day-h,n_groups=len(np.unique(g)),asset_sha256=digest(asset))
        write(receipt,info)
        print('verified',label,info['sha256'],flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--source',type=Path,default=ROOT.parent/'search-ranking-hackathon')
    cli.add_argument('--asset',type=Path,default=ROOT/'v2/models/navec_hudlit.tar')
    args=cli.parse_args()
    for h,day in FOLDS:run(h,day,args.source,args.asset)
