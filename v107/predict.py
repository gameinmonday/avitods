"""Score an input candidate CSV with the standalone conditional normalized gain network."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from v6 import tiny
from v107.train import OUT,ROOT,predict,digest
from v107.model import SlateNet

def infer(path,checkpoint):
    report=json.loads(checkpoint.with_suffix('.json').read_text())
    if digest(checkpoint)!=report['checkpoint']:raise ValueError('Checkpoint checksum mismatch')
    torch.set_num_threads(1)
    data=tiny.csv_data(path,None)
    model=SlateNet(len(data.names))
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    assert sum(v.numel() for v in model.parameters())==report['parameters']
    return predict(model,data,np.arange(len(data.group)))

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input',type=Path,default=ROOT/'data/test.csv.gz')
    folder=ROOT/'v107/reference/slate'
    cli.add_argument('--weights',type=Path,default=(folder if (folder/'test.pt').exists() else OUT)/'test.pt')
    cli.add_argument('--output',type=Path,default=OUT/'scores.csv.gz')
    cli.add_argument('--verify',type=Path,help='Compare both heads against saved .npy predictions from training.')
    args=cli.parse_args()
    heads=infer(args.input,args.weights)
    if args.verify:np.testing.assert_array_equal(heads,np.load(args.verify,mmap_mode='r'))
    keys=pd.read_csv(args.input,usecols=['search_id','item_id'],dtype=str,keep_default_na=False)[['search_id','item_id']]
    assert not keys.duplicated().any() and len(keys)==len(heads)
    keys['score']=np.prod(heads.astype(float),axis=1)
    if args.output.resolve() in (args.input.resolve(),args.weights.resolve()):raise ValueError('Output conflicts with an input')
    args.output.parent.mkdir(exist_ok=True,parents=True)
    keys.to_csv(args.output,index=False)
    print('standalone predictions',len(keys),'queries',keys.search_id.nunique(),args.output,flush=True)
if __name__=='__main__':main()
