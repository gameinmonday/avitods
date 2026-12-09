"""Choose model weights on day 3, audit day 4, then export the official answer."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zlib
import numpy as np
import pandas as pd
from evaluate import PreparedNDCG, blend_scores, paired_delta

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'cache'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
DATA = ROOT / 'data'
KEYS = ['search_id','item_id']
def array(name):
    return np.load(CACHE/(name+'.npy'),mmap_mode='r')

def choose():
    mask=array('valid_mask')
    g=array('g_train')[mask]
    items=array('item_train')[mask]
    target=array('y_train')[mask]
    days=array('day_train')[mask]
    b=array('pred_boost_valid')
    c=array('pred_cat_valid')
    n=array('pred_nn_valid')
    tune=days==3
    metric=PreparedNDCG(g[tune],items[tune],target[tune])
    tree_scores={}
    for cat_weight in (0.,.5,1.):
        pred=blend_scores(g[tune],b[tune],c[tune],cat_weight)
        tree_scores[cat_weight]=metric.mean(pred)
    cw=max(tree_scores,key=tree_scores.get)
    tree=blend_scores(g,b,c,cw)
    w_grid=np.arange(1,10)/10
    scores={float(w):metric.mean(blend_scores(g[tune],tree[tune],n[tune],w)) for w in w_grid}
    w_mix=max(scores,key=scores.get)
    choices={0.:tree_scores[cw],w_mix:scores[w_mix],1.:metric.mean(n[tune])}
    w_final=max(choices,key=choices.get)
    chosen={'cat_weight_in_trees':cw,'neural_weight_in_mixture':w_mix,'submitted_neural_weight':w_final,
            'day3_tree_selection':tree_scores,'day3_blend_selection':scores,'day3_family_selection':choices}
    # All choices are frozen here before the holdout metric is constructed.
    (OUT/'choice.json').write_text(json.dumps(chosen,indent=2))
    names=json.loads((CACHE/'names.json').read_text())
    baseline=array('X_train')[:,names.index('pctr')][mask]
    candidates={'pctr':baseline,'lightgbm':b,'catboost':c,'boosting':tree,'neural':n,
                'mixture':blend_scores(g,tree,n,w_mix),'submitted':blend_scores(g,tree,n,w_final)}
    report={'selection':chosen}
    for day in (3,4):
        rows=days==day
        met=PreparedNDCG(g[rows],items[rows],target[rows])
        per={name:met.per_query(pred[rows]) for name,pred in candidates.items()}
        report['day'+str(day)]={'queries':len(met.ideal),'positive_queries':int((met.ideal>0).sum()),
            'ndcg':{name:float(np.nanmean(vals)) for name,vals in per.items()},
            'paired_deltas':{name:paired_delta(per['mixture'],per[name]) for name in ('boosting','catboost','neural','pctr')}}
    print(json.dumps(report,indent=2),flush=True)
    (OUT/'validation.json').write_text(json.dumps(report,indent=2))

def earlier():
    s=json.loads((OUT/'choice.json').read_text())
    folder=ROOT/'fold2'/'cache'
    def arr(name): return np.load(folder/(name+'.npy'),mmap_mode='r')
    g=arr('g_test')
    item=arr('item_test')
    y=arr('y_test')
    cat_weight=s['cat_weight_in_trees']
    if cat_weight==0:
        tree=arr('pred_boost_test')
    elif cat_weight==1:
        tree=arr('pred_cat_test')
    else:
        tree=blend_scores(g,arr('pred_boost_test'),arr('pred_cat_test'),cat_weight)
    n=arr('pred_nn_test')
    score=blend_scores(g,tree,n,s['neural_weight_in_mixture'])
    metric=PreparedNDCG(g,item,y)
    names=json.loads((folder/'names.json').read_text())
    comparison={'pctr':arr('X_test')[:,names.index('pctr')],'boosting':tree,'neural':n,'mixture':score}
    if (folder/'pred_cat_test.npy').exists():
        comparison['catboost']=arr('pred_cat_test')
    report={'queries':len(metric.ideal),'positive_queries':int((metric.ideal>0).sum()),
            'ndcg':{key:metric.mean(val) for key,val in comparison.items()}}
    (OUT/'earlier.json').write_text(json.dumps(report,indent=2))
    print(report)

def output():
    s=json.loads((OUT/'choice.json').read_text())
    g=array('g_test')
    cw=s['cat_weight_in_trees']
    w=s['submitted_neural_weight']
    def fetch_boost():
        if cw==0: return array('pred_boost_test')
        if cw==1: return array('pred_cat_test')
        return blend_scores(g,array('pred_boost_test'),array('pred_cat_test'),cw)
    if w==1:
        pred=array('pred_nn_test')
    elif w==0:
        pred=fetch_boost()
    else:
        pred=blend_scores(g,fetch_boost(),array('pred_nn_test'),w)
    assert pred.shape==(len(g),) and np.isfinite(pred).all()
    keytypes={k:'string' for k in KEYS}
    test=pd.read_csv(DATA/'test.csv.gz',usecols=KEYS,dtype=keytypes,keep_default_na=False)
    sample=pd.read_csv(DATA/'sample_submission.csv',dtype=keytypes,keep_default_na=False)
    assert test.columns.to_list()==KEYS and sample.columns.to_list()==KEYS+['score']
    if test.equals(sample[KEYS]):
        sample['score']=pred
    else:
        sample=sample[KEYS].merge(test.assign(score=pred),on=KEYS,how='left',validate='one_to_one',sort=False)
    assert np.isfinite(sample.score).all() and len(sample)==len(test) and not sample.duplicated(KEYS).any()
    csvpath=OUT/'submission.csv'
    sample.to_csv(csvpath,index=False,float_format='%.17g')
    temp=OUT/'pack-in-progress.txt'
    if temp.exists():
        temp.unlink()
    subprocess.run([sys.executable,str(DATA/'pack_submission.py'),str(csvpath),'--candidates',str(DATA/'test.csv.gz'),'--output',str(temp)],check=True)
    # Independently unpack and compare every position with a NumPy sort of the input scores.
    keyrows=test.itertuples(index=False,name=None)
    h=hashlib.sha256()
    for query,item in keyrows:
        h.update(f'{len(query)}:{query}{len(item)}:{item}'.encode())
    lines=temp.read_text(encoding='ascii').splitlines()
    assert len(lines)==3 and lines[0]=='BOOTCAMP-TOP10-1' and h.hexdigest()==lines[1]
    ids=array('item_test')
    sizes=np.bincount(g)
    fmt='u1' if sizes.max()<=256 else '<u2' if sizes.max()<=65536 else '<u4'
    packed=np.frombuffer(zlib.decompress(base64.b64decode(lines[2],validate=True)),dtype=fmt)
    ranking=np.lexsort((ids,-pred,g))
    rank=np.arange(len(g))-np.repeat(np.r_[0,sizes.cumsum()[:-1]],sizes)
    expected=ids[ranking][rank<10]
    np.testing.assert_array_equal(packed,expected)
    target=OUT/'submission-top10.txt'
    temp.replace(target)
    print('Verified',len(test),'pairs,',len(sizes),'searches,',len(packed),'top ten indices,',target.stat().st_size,'packed bytes.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['choose','earlier','export'])
    args=p.parse_args()
    {'choose':choose,'earlier':earlier,'export':output}[args.stage]()
