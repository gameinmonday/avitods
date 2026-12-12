"""Read the day-four outcomes only after all unlabelled predictions are frozen and checksummed."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import json
from evaluate import PreparedNDCG,group_starts
from v19.bench import ROOT,write,digest
from v27.uncertainty import ci
OUT=ROOT/'results_v98/gap'
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--directory',type=Path,required=True)
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--routing',action='store_true')
    args=cli.parse_args();dst=args.directory.resolve()
    folder=dst/('routed_scores' if args.routing else 'gap_scores')
    suffix='_routed' if args.routing else ''
    assert (dst/'.isolated98').read_text()==str(args.work.resolve())
    receipt=json.loads((folder/'predictions.json').read_text())
    assert len(receipt['files'])==(37 if args.routing else 25)
    for name,signature in receipt['files'].items():
        assert digest(folder/f'{name}.npy')==signature
    key=['search_id','item_id']
    test=pd.read_csv(dst/'data/test.csv.gz',dtype=str,keep_default_na=False,usecols=key+['day'])
    assert test.day.eq('4').all() and not test.duplicated(key).any()
    assert 'target' not in pd.read_csv(dst/'data/test.csv.gz',nrows=0).columns
    # No data from other dates enter the score columns.
    parts=[]
    for frame in pd.read_csv(ROOT/'data/train.csv.gz',usecols=key+['day','target'],dtype={k:str for k in key},chunksize=120000,keep_default_na=False):
        parts.append(frame.loc[frame.day==4])
    truth=pd.concat(parts)
    np.testing.assert_array_equal(truth.index.to_numpy(),np.load(args.work/'provenance/test_rows.npy'))
    np.testing.assert_array_equal(test[key].to_numpy(),truth[key].to_numpy())
    g=np.load(dst/'cache/g_test.npy')
    item=np.load(dst/'cache/item_test.npy')
    group,_=pd.factorize(test.search_id)
    np.testing.assert_array_equal(group_starts(g),group_starts(group))
    np.testing.assert_array_equal(item,test.item_id.groupby(group).rank(method='first').to_numpy()-1)
    y=truth.target.to_numpy()
    m=PreparedNDCG(g,item,y)
    valid=m.ideal>0
    assert int(valid.sum())==6397
    contact=np.maximum.reduceat(y,m.starts)[valid]==3
    labels=np.load(folder/'clusters.npy')[valid]
    w=np.ones(len(labels))
    vals={k:m.per_query(np.load(folder/f'{k}.npy'))[valid] for k in receipt['files']}
    table=[]
    for name,s in vals.items():
        for base in ['blend99','v3']+(['v6','v86'] if name=='v85' else [])+([name.split('_')[0]+'_67'] if name.endswith('_81') else [])+(['routed_81'] if name in ['linear_81','tilted_81','neural_81'] else []):
            ref=vals[base];diff=s-ref;interval=ci(diff,w,labels)
            table.append(dict(model=name,reference=base,n=len(s),clusters=interval['clusters'],ndcg=s.mean(),ref_ndcg=ref.mean(),delta=interval['mean'],low=interval['ci95'][0],high=interval['ci95'][1],
                wins=int((diff>1e-14).sum()),losses=int((diff< -1e-14).sum()),contact_n=int(contact.sum()),contact_delta=diff[contact].mean()))
    tab=pd.DataFrame(table)
    OUT.mkdir(exist_ok=True,parents=True)
    tab.to_csv(OUT/f'scores{suffix}.csv',index=False,float_format='%.12g')
    write(OUT/f'audit{suffix}.json',dict(rows=len(y),searches=len(m.starts),eligible=int(valid.sum()),contacts=int(contact.sum()),
                  checked_all_keys=True,training_days=[0],holdout=4,embargo_dates=[1,2,3],prediction_receipt=receipt,networks={p.stem:json.loads(p.read_text()) for p in (args.work/'gap_networks').glob('*.json')}))
    print(tab.loc[tab.reference=='blend99',['model','n','ndcg','delta','low','high','wins','losses']].round(7).to_string(index=False),flush=True)
if __name__=='__main__':main()
