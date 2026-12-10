"""Score explicit device configurations only when a query and a title describe the same base model."""
import argparse
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, paired_delta
from v9.pctr_gate import references, make_predictors
from v12.text_margin import predict as v12_score

OUT = ROOT / 'results_v15/text'
SPEC = json.loads((HERE/'text_spec.json').read_text())
TOKENS = re.compile(r'[a-zа-я]+|\d+|[/+]')
ALIASES = {'айфон':'iphone','ифон':'iphone','айфона':'iphone','айфоны':'iphone','самсунг':'samsung',
           'галакси':'galaxy','гэлакси':'galaxy','редми':'redmi','сяоми':'xiaomi','ксяоми':'xiaomi',
           'пиксель':'pixel','про':'pro','макс':'max','ультра':'ultra','мини':'mini','плюс':'plus',
           'ти':'ti','супер':'super','лайт':'lite','фе':'fe','гб':'gb','тб':'tb','гигов':'gb',
           'гигабайт':'gb','гигабайта':'gb','гигабайтов':'gb','террабайт':'tb','терабайт':'tb',
           'райзен':'ryzen','джифорс':'geforce','радеон':'radeon','жтх':'gtx','ртх':'rtx'}
PATTERN = re.compile(r'\b(?:'
    r'(?P<iphone>iphone) (?P<im>(?:[4-9]|1[0-9]|x|xr|xs|se))|'
    r'(?P<galaxy>galaxy|samsung)(?: galaxy)? (?P<gs>[saаcсmz]|fold|flip|note) (?P<gm>\d{1,3})|'
    r'(?P<redmi>redmi)(?: (?P<rn>note|k))? (?P<rm>\d{1,3})|'
    r'(?P<xiaomi>xiaomi) (?P<xm>\d{1,2})|'
    r'(?P<pixel>pixel) (?P<pm>\d{1,2})|'
    r'(?P<gpu>rtx|gtx|rx) (?P<gc>\d{3,4})|'
    r'(?P<ryzen>ryzen) [3579] (?P<rc>\d{4})'
    r')\b')
MOBILE = {'iphone','galaxy','redmi','xiaomi','pixel'}
QUALIFIERS = {'iphone':('pro max','pro','mini','plus','max','s'), 'galaxy':('ultra','plus','fe','lite'),
              'redmi':('pro plus','pro','plus','turbo','lite'), 'xiaomi':('ultra','pro','lite','t pro','t'),
              'pixel':('pro xl','pro','xl','a'), 'rtx':('ti super','ti','super'), 'gtx':('ti','super'),
              'rx':('xtx','xt','gre'), 'ryzen':('x 3 d','x','g','ge','f')}
QUAL = {k:re.compile(r'^\s*('+ '|'.join(v)+r')\b') for k,v in QUALIFIERS.items()}
MEM = re.compile(r'^(?:(?:\d{1,2}\s*(?:gb\s*)?[/+]\s*)?(32|64|128|256|512|1024|2048)\b(?:\s*(gb|tb)\b)?|([12])\s*tb\b)')
VRAM = re.compile(r'^(2|3|4|6|8|10|11|12|16|20|24|32|48)\s*gb\b')
NOT_BARE = re.compile(r'^\s*(?:hz|гц|руб|рублей|мп|mp|ватт|w|вт|mah|мач)\b')

@dataclass(frozen=True)
class Record:
    core: tuple
    variant: str | None
    memory_gb: int | None


def record(value):
    norm=' '.join(ALIASES.get(w,w) for w in TOKENS.findall(value.casefold().replace('ё','е')))
    found=[]
    for match in PATTERN.finditer(norm):
        d=match.groupdict(); tail=norm[match.end():].strip(); core=None
        if d['iphone']: family='iphone';core=d['im']
        elif d['galaxy']: family='galaxy';core={'с':'s','c':'s','а':'a'}.get(d['gs'],d['gs'])+d['gm']
        elif d['redmi']: family='redmi';core=(d['rn'] or '')+d['rm']
        elif d['xiaomi']: family='xiaomi';core=d['xm']
        elif d['pixel']: family='pixel';core=d['pm']
        elif d['ryzen']: family='ryzen';core=d['rc']
        else:family=d['gpu'];core=d['gc']
        if family in ('galaxy','redmi','iphone') and (tail.startswith('+ ') or tail=='+'):
            tail='plus '+tail[1:].lstrip()
        qualifier=QUAL[family].match(tail)
        variant=qualifier[1] if qualifier else None
        if qualifier:tail=tail[qualifier.end():].strip()
        if tail.startswith('5 g '):tail=tail[4:]
        if tail.startswith('на '):tail=tail[3:]
        memory=None
        if family in MOBILE:
            cap=MEM.match(tail)
            if cap:
                if cap[3]:memory=int(cap[3])*1024
                elif cap[2]!='tb' and (cap[2]=='gb' or (int(cap[1])>=64 and not NOT_BARE.match(tail[cap.end():]))):memory=int(cap[1])
        elif family in ('rtx','gtx','rx'):
            cap=VRAM.match(tail)
            if cap:memory=int(cap[1])
        found.append(Record((family,core),variant,memory))
    if len(set(found))!=1:return None
    return found[0]

@lru_cache(maxsize=64000)
def query_record(value):
    value=record(value)
    return value if value and (value.variant or value.memory_gb) else None


def compared(q,t):
    if t is None or t.core!=q.core:return 0.
    output=[]
    for x,y in [(q.variant,t.variant),(q.memory_gb,t.memory_gb)]:
        if x is not None:output.append(0. if y is None else SPEC['match'] if x==y else SPEC['conflict'])
    return sum(output)/len(output) if output else 0.


def check_parser():
    pairs=[('айфон 13 про макс 256','iPhone 13 Pro Max 256GB',.06),('iphone 13 pro max 256','iPhone 13 Mini 128 ГБ',-.08),('iphone 13 pro max 256','iPhone 14 Mini 128 ГБ',0),('iphone 13 pro max','iPhone 13',0),('iphone 13','iphone 13 mini',0),('Redmi Note 12 Pro 256','Redmi Note 12 Pro 8/256 GB',.06),('RTX 4060 Ti 8GB','RTX4060 Ti 16 ГБ',-.01),('Pixel 8 Pro 1TB','Google Pixel 8 Pro 1024ГБ',.06),('Samsung S23 Ultra 256','Samsung Galaxy S23 Ultra 12/256Гб',.06),('Ryzen 7 7800X3D','Ryzen 7 7800X',-.08),('RTX 4060 Ti 8GB','GTX 4060 Ti 8GB',0),('iPhone 13 256 Гб','iPhone 13 256 рублей',0)]
    for a,b,y in pairs:
        got=compared(record(a),record(b));np.testing.assert_allclose(got,y,rtol=0,atol=1e-10,err_msg=a+'/'+b)


def feature(part):
    check_parser(); arrays=[]
    for df in pd.read_csv(ROOT/f'data/{part}.csv.gz',usecols=['query','title'],dtype=str,keep_default_na=False,chunksize=90000):
        codes,unique=pd.factorize(df['query'],sort=False)
        records=[query_record(x) for x in unique];take=np.flatnonzero(np.asarray([x is not None for x in records])[codes]);values=np.zeros(len(df),np.float32); titles=df['title'].to_numpy()
        for i in take:values[i]=compared(records[codes[i]],record(titles[i]))
        arrays.append(values)
    result=np.concatenate(arrays);dest=OUT/f'spec_{part}.npy';tmp=dest.with_suffix('.partial.npy');np.save(tmp,result);tmp.replace(dest);print('nonzero rows',np.count_nonzero(result),len(result),flush=True)


def measure(f):
    return {'eligible':len(f),'affected_queries':int(f.affected.sum()),'queries_with_ndcg_change':int((f.candidate!=f.v12).sum()),'v12':float(f.v12.mean()),'blend99':float(f.blend99.mean()),'candidate':float(f.candidate.mean()),'vs_v12':paired_delta(f.candidate,f.v12),'vs_blend99':paired_delta(f.candidate,f.blend99)}


def eval_days():
    spec_hash=hashlib.sha256((HERE/'text_spec.json').read_bytes()).hexdigest()
    days=np.load(ROOT/'cache/day_train.npy',mmap_mode='r');phrases=np.load(ROOT/'results_v9/text/phrase_train.npy',mmap_mode='r');residuals=np.load(OUT/'spec_train.npy',mmap_mode='r');assert len(days)==len(residuals)
    old=pd.read_csv(ROOT/'results_v12/text_margin/per_query.csv.gz',usecols=['day','query_index','candidate','blend99']);tables=[]
    for d in range(5):
        group,item,y,v3,tiny,pctr,_=references(d);anchor=make_predictors(group,v3,tiny,pctr)[0];model=v12_score(group,item,anchor,phrases[days==d]);res=residuals[days==d];met=PreparedNDCG(group,item,y); pos=met.ideal>0
        f=pd.DataFrame({'query_index':met.group_ids[pos],'day':d,'blend99':met.per_query(anchor)[pos],'v12':met.per_query(model)[pos],'candidate':met.per_query(model+res)[pos],'affected':np.maximum.reduceat(res!=0,met.starts)[pos]});ref=old[old.day==d].set_index('query_index').loc[f.query_index];np.testing.assert_allclose(f.v12,ref.candidate,atol=2e-15,rtol=0);np.testing.assert_allclose(f.blend99,ref.blend99,atol=2e-15,rtol=0);tables.append(f)
    full=pd.concat(tables,ignore_index=True);by={str(d):measure(f) for d,f in enumerate(tables)};summary=measure(full);early=measure(full[full.day<3]);late=measure(full[full.day>=3]);ok=(early['vs_v12']['mean']>0 and late['vs_v12']['mean']>0 and all(by[str(d)]['vs_v12']['mean']>0 for d in (3,4)) and summary['vs_v12']['ci95'][0]>0);report={'spec_sha256':spec_hash,'by_day':by,'early_0_2':early,'late_3_4':late,'all':summary,'qualified_for_test':bool(ok)};(OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');full.to_csv(OUT/'per_query.csv.gz',index=False,float_format='%.17g');print(json.dumps({'qualified':bool(ok),'all':summary,'early':early,'late':late},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','evaluate','backtest']);a=p.parse_args();OUT.mkdir(exist_ok=True,parents=True)
    if a.stage in ('prepare','backtest'):feature('train')
    if a.stage in ('evaluate','backtest'):eval_days()
