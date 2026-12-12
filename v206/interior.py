"""Frozen V196 price-side corrections, applied only to V201 positions four to ten."""
from v186.context import current,against,trial,ROOT,np,pd,write,digest,original,ci
from v201.sequence import OUT as ANCHOR,signals,continuous,codes
from v196.interior import NAMES,edit,changes
import json
OUT=ROOT/'results_v206/interior'
ALL=['v201',*NAMES]
SPEC=dict(primary=NAMES[0],controls=NAMES[1:],anchor='V201 follow',
          sources={p:digest(ROOT/p) for p in ('v186/context.py','v180/context.py','v201/sequence.py','v196/history.py','v196/scarcity.py','v196/interior.py','v200/evaluate.py','v206/prior.sha256')},
          development='Preserve all V196 parameters. V196 middle was suggested by the observed prefix decomposition, so reported validation and gap scores are exploratory.',
          rule='Use continuous V201 values after the view-order bonus and title adjustment. Freeze V201 ranks 1–3 and after 10. Only sort positions 4–10 by continuous V201 plus the combined price-side correction (controls isolate supply and pCTR-weighted terms). Preserve lexical item tie breaks.',
          gate='Positive D0–2 aggregate, D3 with 3 of 5 positive groups, D4, late, total and both weighted summaries vs V201. Inspect direct contact, D0→4 and censored histories. Historical dates reused.')
def verify_sources():
    for line in (ROOT/'v206/prior.sha256').read_text().splitlines():
        checksum,path=line.split()
        assert digest(ROOT/path)==checksum,path
    for folder,path in [('history','v196/scarcity.py'),('interior','v196/interior.py')]:
        rec=json.loads((ROOT/f'results_v196/{folder}/choice.json').read_text())
        assert digest(ROOT/path)==rec['sha256']
        for filename,checksum in rec['sources'].items():
            assert digest(ROOT/filename)==checksum,filename

def features(b,a,x):
    return signals(b,a,x),changes(b,a)
def apply(b,base,f):
    original,options=f
    prior=continuous(b,base,original)
    return dict(v201=prior,**edit(b,prior,options))
def run(b,a,base):
    return apply(b,base,features(b,a,codes()[b.d.rows]))
def score(b,a,z):
    return run(b,a,current(b,a,z)[0])

def relative():
    a=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(ANCHOR/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(a.v201,ref.loc[a.query_index,'follow'])
    a['component']=original().set_index('query_index').loc[a.query_index,'component'].to_numpy()
    rows=[]
    for d,f in [*a.groupby('day'),('all',a),('early',a[a.day<3]),('late',a[a.day>=3]),('contacts',a[a.n_contacts>0]),*[(f'd3_{i}',v) for i,v in a[a.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in NAMES:
            delta=(f[k]-f.v201).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=k,n=len(f),candidate=f[k].mean(),v201=f.v201.mean(),delta=c['mean'],
                    low95=c['ci95'][0],high95=c['ci95'][1],weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),
                    wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'vs_v201.csv',index=False)
    act=pd.read_csv(OUT/'actions.csv',float_precision='round_trip')
    base=pd.read_csv(ANCHOR/'actions.csv',float_precision='round_trip').query("name=='follow'").set_index('day')
    for col in ['weighted_opens','weighted_contacts','open_slots','contact_slots']:
        act[col]-=act.day.map(base[col])
    np.testing.assert_array_equal(act.loc[act.name=='v201',['weighted_opens','weighted_contacts','open_slots','contact_slots']].to_numpy(),0.)
    act=act[act.name.isin(NAMES)].copy()
    assert not act[['open_slots','contact_slots']].to_numpy().any()
    act.to_csv(OUT/'actions_vs_v201.csv',index=False)
    totals=[]
    for k in NAMES:
        t=table[table.model==k].set_index('period')
        print(k,'vs V201 x 1e6',t.delta.mul(1e6).round(1).to_dict(),'weighted all/late',t.loc[['all','late'],'weighted_delta'].mul(1e6).round(1).tolist(),flush=True)
        s=act[act.name==k]
        for tag,f in [*s.groupby('day'),('all',s),('late',s[s.day>=3]),('early',s[s.day<3])]:
            op,con=f.weighted_opens.sum()/f.n.sum(),f.weighted_contacts.sum()/f.n.sum()
            assert abs(op+con-t.loc[str(tag),'delta'])<1.e-14
            totals.append(dict(period=tag,model=k,n=f.n.sum(),open_delta=op,contact_delta=con,open_slots=0,contact_slots=0))
    pd.DataFrame(totals).to_csv(OUT/'direct_vs_v201.csv',index=False)

if __name__=='__main__':
    verify_sources()
    trial('v206/interior.py',SPEC,OUT,score,ALL)
    against(OUT,ALL)
    relative()
    verify_sources()
