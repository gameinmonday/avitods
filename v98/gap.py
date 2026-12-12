"""Fit frozen V3 on day zero, skip three complete dates and predict the label-free fourth day."""
import argparse,csv,gzip,json,os,sys
from pathlib import Path
import numpy as np
from all_days import fold_runner as fold
from v19.bench import ROOT,write,digest
OUT=ROOT/'results_v98/gap'
def split(src,folder):
    data=folder/'data';data.mkdir(exist_ok=True,parents=True)
    rows={0:[],4:[]}
    with gzip.open(src,'rt',encoding='utf-8',newline='') as f, gzip.open(data/'train.csv.gz','wt',encoding='utf-8',newline='',compresslevel=1) as train,gzip.open(data/'test.csv.gz','wt',encoding='utf-8',newline='',compresslevel=1) as test,(data/'sample_submission.csv').open('w',newline='') as sample:
        reader=csv.reader(f);header=next(reader)
        day=header.index('day')
        assert header[-1]=='target' and header[:2]==['search_id','item_id']
        tr,te,sm=[csv.writer(fp,lineterminator='\n') for fp in (train,test,sample)]
        tr.writerow(header);te.writerow(header[:-1]);sm.writerow(['search_id','item_id','score'])
        for i,r in enumerate(reader):
            d=int(r[day])
            if d not in rows:continue
            rows[d].append(i)
            if d==0:tr.writerow(r)
            else:
                te.writerow(r[:-1])
                sm.writerow([*r[:2],0])
    p=folder/'provenance';p.mkdir(exist_ok=True)
    for d,k in [(0,'train'),(4,'test')]:
        np.save(p/f'{k}_rows.npy',np.array(rows[d],np.int64))
    assert len(rows[0])==696351 and len(rows[4])==646811
    write(p/'split.json',dict(train_days=[0],prediction_day=4,skipped=[1,2,3],training_rows=len(rows[0]),evaluation_rows=len(rows[4])))
    print('D0 only',len(rows[0]),'D4 without target',len(rows[4]),flush=True)
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,default=ROOT)
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--navec',type=Path,default=ROOT/'v2/models/navec_hudlit.tar')
    args=cli.parse_args();dst=args.work.resolve()
    if not (dst/'provenance/split.json').exists():
        if dst.exists() and any(dst.iterdir()):raise ValueError('Use an empty work directory for a new fold')
        fold.init(dst,args.source,args.navec)
        split(ROOT/'data/train.csv.gz',dst)
    assert json.loads((dst/'provenance/split.json').read_text())['skipped']==[1,2,3]
    fold.check_data(dst)
    for name,cmd in fold.STEPS:fold.step(dst,name,cmd)
    write(OUT/'base.json',dict(**json.loads((dst/'provenance/split.json').read_text()),pin=fold.PIN,base_sha256=digest(dst/'v3/final_test.npy'),stages=[a for a,b in fold.STEPS]))
if __name__=='__main__':main()
