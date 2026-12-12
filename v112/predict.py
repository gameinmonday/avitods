"""Score a raw candidate file with the four heads of V112."""
import argparse,json
from pathlib import Path
import torch
import numpy as np
from v112.model import FactorNet,predict,scores
from v108.predict import inputs,ROOT,digest

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input',type=Path,default=ROOT/'data/test.csv.gz')
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--score',choices=['expected','utility','act','contact_gain','open_gain'],default='expected')
    cli.add_argument('--verify',action='store_true',help='Check against local training outputs')
    args=cli.parse_args()
    if args.input.resolve()==args.output.resolve():raise ValueError('Input collision')
    torch.set_num_threads(1)
    folder=ROOT/'results_v112/factor'
    ref=ROOT/'v112/reference/factor'
    if not (ref/'test.pt').is_file():ref=folder
    meta=json.loads((ref/'test.json').read_text())
    if digest(ref/'test.pt')!=meta['checkpoint']:raise ValueError('Model checksum mismatch')
    keys,data=inputs(args.input)
    model=FactorNet(len(data.names))
    model.load_state_dict(torch.load(ref/'test.pt',map_location='cpu',weights_only=True))
    assert sum(p.numel() for p in model.parameters())==meta['parameters']
    pred=predict(model,data,np.arange(len(data.group)))
    if args.verify:
        np.testing.assert_array_equal(np.load(folder/'test.npy',mmap_mode='r'),pred)
        np.testing.assert_array_equal(data.x[:,-18:],np.load(ROOT/'results_v108/behavior/inputs_test.npy',mmap_mode='r'))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    keys.assign(score=scores(pred)[args.score]).to_csv(args.output,index=False)
    print(len(keys),keys.search_id.nunique(),args.score,meta['parameters'],digest(args.output),flush=True)
if __name__=='__main__':main()
