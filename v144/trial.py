"""Measure wheel geometry contradictions only when a fully matching alternative exists."""
from v138.cache import ROOT,trial,write,digest,pd,np
from v144.wheels import request,classify,check
from v118.skip import adjustment
from v142.add import text_delta
from v79.stress import original
from v27.uncertainty import ci
OUT=ROOT/'results_v144/wheels'
PURPOSE=ROOT/'results_v142/combined'
NAMES=['fit','conflict','exact','purpose','combined']
SPEC=dict(primary='fit',anchor='V109 veto',secondary='V142 purpose plus fit',
    parser=digest(ROOT/'v144/wheels.py'),category=10,penalty=.24,bonus=.08,
    hypothesis='Typed tyre and wheel dimensions can expose an incompatible alternative despite similar shared digits or punctuation. V19 excluded wheel fitment.',
    rule='Recognize width, aspect ratio, rim diameter, rim width, hole count and bolt circle. No penalty for missing or ambiguous dimensions. On a slate containing a complete match AND an explicit conflict add .08 for a complete match and subtract .24 for conflict. Partial evidence without contradiction is neutral. Controls isolate penalty and bonus on the same slates.',
    gate='Positive early, D3 (including at least three parts), D4, late and total, also weighted late and total relative to V109. Inspect direct contacts. Compare the same primary adjustment to V142 purpose with no tuning. Require stress and temporal checks before release.')

def prepare():
    ids=np.load(ROOT/'cache/g_train.npy',mmap_mode='r')
    values=np.zeros(len(ids),np.int8)
    start=0
    for f in pd.read_csv(ROOT/'data/train.csv.gz',usecols=['query','title','category'],keep_default_na=False,chunksize=90000):
        idx=np.flatnonzero(f.category.to_numpy()==SPEC['category'])
        q=f['query'].to_numpy()
        title=f['title'].to_numpy()
        for i in idx:
            fields=request(q[i])
            if fields:values[start+i]=classify(fields,title[i])
        start+=len(f)
    assert start==len(values)
    write(OUT/'parser.json',dict(rows=start,checks=check(),match=int((values>0).sum()),conflict=int((values<0).sum())))
    np.save(OUT/'train.npy',values)
    print('classified',start,flush=True)

def changes(b,code):
    exact=code==1
    conflict=code==-1
    active=np.logical_or.reduceat(exact,b.starts)&np.logical_or.reduceat(conflict,b.starts)
    allowed=np.repeat(active,b.sizes)
    penalty=-SPEC['penalty']*(allowed&conflict)
    bonus=SPEC['bonus']*(allowed&exact)
    return dict(fit=penalty+bonus,conflict=penalty,exact=bonus),active

def scoring(b,a,z):
    code=np.load(OUT/'train.npy',mmap_mode='r')[b.d.rows]
    assert (a[code!=0,3]==SPEC['category']).all()
    deltas,active=changes(b,code)
    role=np.load(ROOT/'results_v134/grammar/train.npy',mmap_mode='r')[b.d.rows]
    purpose=np.load(ROOT/'results_v140/preposition/train.npy',mmap_mode='r')[b.d.rows]
    p=z+adjustment(b,a)+text_delta(b,a,role,purpose)['purpose']
    write(OUT/f'coverage_{b.d.name}.json',dict(slates=int(active.sum()),
          eligible=int((active&(np.maximum.reduceat(b.d.y,b.starts)>0)).sum()),
          exact=int((deltas['fit']>0).sum()),conflict=int((deltas['fit']<0).sum())))
    return {**{k:z+x for k,x in deltas.items()},'purpose':p,'combined':p+deltas['fit']}

def paired():
    d=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    parent=pd.read_csv(PURPOSE/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(d.purpose,parent.loc[d.query_index,'purpose'])
    clusters=original().set_index('query_index').loc[d.query_index]
    np.testing.assert_array_equal(clusters.day,d.day)
    d['component']=clusters.component.to_numpy()
    rows=[]
    for label,q in [*d.groupby('day'),('all',d),('early',d[d.day<3]),('late',d[d.day>=3]),('contacts',d[d.n_contacts>0])]:
        group=pd.MultiIndex.from_frame(q[['day','component']])
        for name,ref in [('fit','v109'),('conflict','v109'),('exact','v109'),('combined','purpose')]:
            delta=(q[name]-q[ref]).to_numpy()
            u=ci(delta,np.ones(len(q)),group)
            rows.append(dict(name=name,ref=ref,period=label,n=len(q),ndcg=q[name].mean(),baseline=q[ref].mean(),
                            delta=u['mean'],low95=u['ci95'][0],high95=u['ci95'][1],
                            weighted_delta=np.average(delta,weights=q.pooled_odds.clip(.2,5.)),
                            wins=int((delta>1.e-14).sum()),losses=int((delta< -1.e-14).sum())))
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/'paired.csv',index=False)
    print(tab[tab.period=='all'].to_string(index=False))
    a=pd.read_csv(OUT/'actions.csv').groupby('name').sum()
    direct=[]
    for row in rows:
        if row['period']!='all':continue
        k,r=row['name'],row['ref']
        diff=(a.loc[k]-a.loc[r])
        opens=diff.weighted_opens/len(d)
        calls=diff.weighted_contacts/len(d)
        np.testing.assert_allclose(row['delta'],opens+calls,atol=1.e-14,rtol=0)
        direct.append(dict(name=k,ref=r,open_gain=opens,contact_gain=calls,extra_contacts=int(diff.contact_slots),
                           extra_opens=int(diff.open_slots)))
    pd.DataFrame(direct).to_csv(OUT/'direct.csv',index=False)
if __name__=='__main__':
    check()
    prepare()
    trial('v144/trial.py',SPEC,OUT,scoring,NAMES)
    paired()
