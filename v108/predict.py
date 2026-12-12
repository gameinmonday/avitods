"""Independently recompute all raw features and score the V108 and V109 micro models."""
import argparse,json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import pandas as pd
import numpy as np
import torch
from v6 import tiny
from v2.offer_shape import features
from v20 import recent
from v108.signals import ROOT,digest,block
from v85.train import predict as score_one
from v107.model import SlateNet,predict as score_slate

def inputs(path):
    raw=['pctr','price','item_age_days','category','location_id','user_known','user_history_present',
         'user_views_7d','user_item_views_7d','user_logcat_views_7d','user_item_hours_since_view',
         'user_logcat_view_share_7d','user_logcat_hours_since_view','user_logcat_median_view_price_7d',
         'price_vs_user_logcat_median_7d']
    schema={k:'float32' for k in raw};schema.update(day='int16',search_id='string',item_id=str)
    df=pd.read_csv(path,dtype=schema,usecols=list(schema))
    keys=df[['search_id','item_id']]
    assert not keys.duplicated().any() and not keys.isnull().any().any()
    assert keys.search_id.is_monotonic_increasing
    g=pd.factorize(keys.search_id,sort=False)[0].astype(np.int32)
    day=df.day.to_numpy()
    item=pd.util.hash_pandas_object(df.item_id,index=False).to_numpy()
    assert ((g[1:]!=g[:-1])|(day[1:]==day[:-1])).all()
    x=np.column_stack([df[raw].to_numpy(),np.bincount(g)[g],df.pctr.groupby(g).rank(method='average',pct=True)]).astype('float32')
    shape=features(x,g,raw)
    mat=np.empty((len(x),18),dtype='float16')
    with TemporaryDirectory() as d:
        folder=Path(d)
        (folder/'cache').mkdir()
        np.save(folder/'cache/day_test.npy',day)
        with patch.object(recent,'ROOT',folder),patch.object(recent,'keys',return_value=item):
            for k in np.unique(day):
                ix=np.flatnonzero(day==k)
                names,mat[ix]=block('test',ix,g,x,shape)
    data=tiny.csv_data(path,None)
    np.testing.assert_array_equal(data.group,g)
    return keys,replace(data,x=np.column_stack([data.x,mat]),names=data.names+names)

def infer(data,version,verify):
    family={108:'behavior',109:'combined'}[version]
    path=ROOT/f'v{version}/reference/{family}'
    folder=ROOT/f'results_v{version}/{family}'
    if not (path/'test.pt').is_file():path=folder
    meta=json.loads((path/'test.json').read_text())
    if digest(path/'test.pt')!=meta['checkpoint']:raise ValueError('Model checksum mismatch')
    model=(tiny.TinyRanker if version==108 else SlateNet)(len(data.names))
    model.load_state_dict(torch.load(path/'test.pt',map_location='cpu',weights_only=True))
    assert sum(p.numel() for p in model.parameters())==meta['parameters']
    heads=(score_one if version==108 else score_slate)(model,data,np.arange(len(data.group)))
    if verify:
        np.testing.assert_array_equal(np.load(folder/'test.npy',mmap_mode='r'),heads)
    return heads

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input',type=Path,default=ROOT/'data/test.csv.gz')
    cli.add_argument('--output-dir',type=Path,required=True)
    cli.add_argument('--versions',type=int,nargs='+',choices=[108,109],default=[108,109])
    cli.add_argument('--verify',action='store_true',help='Match both logits after sigmoid and all engineered coordinates with local training outputs.')
    args=cli.parse_args()
    torch.set_num_threads(1)
    keys,data=inputs(args.input)
    if args.verify:
        np.testing.assert_array_equal(data.x[:,-18:],np.load(ROOT/'results_v108/behavior/inputs_test.npy',mmap_mode='r'))
    args.output_dir.mkdir(exist_ok=True,parents=True)
    for version in args.versions:
        out=args.output_dir/f'v{version}.csv.gz'
        if out.resolve()==args.input.resolve():raise ValueError('Input collision')
        p=infer(data,version,args.verify)
        keys.assign(score=np.prod(p.astype(float),axis=1)).to_csv(out,index=False)
        print(version,len(keys),keys.search_id.nunique(),out,flush=True)
if __name__=='__main__':main()
