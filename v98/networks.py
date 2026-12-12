"""Train all 3 V6 networks, V85 and matched V86 in the isolated D0 corpus."""
import argparse
from pathlib import Path
import numpy as np
import torch
from v6 import tiny
from v85 import train as u
from v86 import train as c
from v19.bench import write,digest
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('models',nargs='+')
    args=cli.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    folder=args.work/'gap_networks';folder.mkdir(exist_ok=True)
    train=tiny.csv_data(args.work/'data/train.csv.gz',None)
    test=tiny.csv_data(args.work/'data/test.csv.gz',None)
    assert np.all(train.day==0) and np.all(test.day==4)
    mask=np.ones(len(train.day),bool)
    for model in args.models:
        path=folder/f'{model}.pt'
        if model in ['85','86']:
            module=u if model=='85' else c
            m,meta=module.fit(train,mask)
            torch.save(m.state_dict(),path)
            pred=module.predict(m,test,np.arange(len(test.day)))
        else:
            tiny.DEFAULTS['seed']=int(model)
            m,meta=tiny.train_checkpoint(train,mask,path,threads=1)
            pred=tiny.predict_proba(m,meta,test)
        np.save(folder/f'{model}.npy',pred)
        write(folder/f'{model}.json',dict(rows=len(train.day),held_out=len(test.day),score_sha256=digest(folder/f'{model}.npy'),weights=digest(path),params=sum(p.numel() for p in m.parameters())))
        print('done',model,pred.shape,flush=True)
if __name__=='__main__':main()
