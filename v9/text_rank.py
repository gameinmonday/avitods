"""Compare a fixed phrase/model alignment correction against V3 and its 99/1 tiny blend."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, blend_scores, paired_delta
from v8.data import load_split
from v9.fusion import tiny_scores

OUT=ROOT/'results_v9/text'
SPEC=json.loads((HERE/'text_recipe.json').read_text())

def save(name,obj):
    p=OUT/name;t=p.with_suffix('.partial');t.write_text(json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False)+'\n');t.replace(p)

def sample(day,weights):
    d=load_split(day,labels=True);m=PreparedNDCG(d.group,d.item,d.y);eligible=m.ideal>0
    base=d.incumbent;anchor=blend_scores(d.group,base,tiny_scores(d),.01); resid=np.load(OUT/'phrase_train.npy',mmap_mode='r')[d.rows]
    frame=pd.DataFrame({'query_index':m.group_ids[eligible],'day':day,'v3':m.per_query(base)[eligible], 'anchor':m.per_query(anchor)[eligible]})
    for w in weights: frame[str(w)]=m.per_query(anchor+w*resid)[eligible]
    reference=pd.read_csv(ROOT/'results_all_days/per_query.csv.gz',usecols=['day','query_index','v3','blend_1pct']); reference=reference.loc[reference.day==day].set_index('query_index').loc[frame.query_index]
    np.testing.assert_allclose(frame['anchor'],reference.blend_1pct,atol=2e-15,rtol=0);np.testing.assert_allclose(frame.v3,reference.v3,atol=2e-15,rtol=0)
    return frame

def measure(f,name):
    return {'eligible':len(f),'v3':float(f.v3.mean()),'anchor_99_1':float(f.anchor.mean()),'score':float(f[name].mean()),'vs_v3':paired_delta(f[name],f.v3), 'vs_99_1':paired_delta(f[name],f.anchor),'queries_with_ndcg_change':int(np.count_nonzero(f[name]!=f.anchor))}

def early():
    weights=SPEC['weights'];frames=[sample(day,weights) for day in (0,1,2)];pooled=pd.concat(frames); early={str(w):measure(pooled,str(w)) for w in weights};w=max(weights,key=lambda x:(early[str(x)]['score'],-x));locked={'chosen_weight':w,'early_improvement':early[str(w)]['vs_99_1']['mean']>0,'early_by_weight':early,'early_daily':{str(i):measure(f,str(w)) for i,f in enumerate(frames)},'recipe_sha256':hashlib.sha256((HERE/'text_recipe.json').read_bytes()).hexdigest()};save('freeze.json',locked);pooled[['day','query_index','v3','anchor',str(w)]].rename(columns={str(w):'candidate'}).to_csv(OUT/'early_queries.csv.gz',index=False,float_format='%.17g');print('early',w,early,flush=True)

def confirm():
    locked=json.loads((OUT/'freeze.json').read_text());w=locked['chosen_weight'];frame=sample(3,[w]);stats=measure(frame,str(w));passed=bool(locked['early_improvement'] and stats['vs_99_1']['mean']>0);save('confirmation.json',{'weight':w,'early_accepted':locked['early_improvement'],'d3':stats,'confirmed':passed});frame.rename(columns={str(w):'candidate'}).to_csv(OUT/'d3_queries.csv.gz',index=False,float_format='%.17g');print('d3',passed,stats,flush=True)

def audit():
    d3=json.loads((OUT/'confirmation.json').read_text());w=d3['weight'];frame=sample(4,[w]).rename(columns={str(w):'candidate'});stats=measure(frame,'candidate');f=pd.concat([pd.read_csv(OUT/'early_queries.csv.gz',float_precision='round_trip'),pd.read_csv(OUT/'d3_queries.csv.gz',float_precision='round_trip'),frame],ignore_index=True);f.to_csv(OUT/'per_query.csv.gz',index=False,float_format='%.17g');answer={'chosen_early_weight':w,'confirmed_on_d3':d3['confirmed'],'day4_diagnostic_only':not d3['confirmed'],'by_day':{str(k):measure(g,'candidate') for k,g in f.groupby('day')},'pooled_all_days':measure(f,'candidate')};save('report.json',answer);print('d4',stats,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['early','confirm','audit']);a=p.parse_args();{'early':early,'confirm':confirm,'audit':audit}[a.stage]()
