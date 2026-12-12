"""Exploratory V196 variant protecting the three leaders and all ten incumbent offers."""
from v186.context import current,against,trial,ROOT,np,pd,write,digest
from v196.scarcity import changes,OUT as HISTORY
from v194.common import gap_data
from v200.evaluate import compare,observe
OUT=HISTORY.parent/'interior'
NAMES=['middle','middle_supply','middle_gap']
SPEC=dict(primary=NAMES[0],controls=NAMES[1:],anchor='V183 expensive',
          sources={p:digest(ROOT/p) for p in ('v186/context.py','v194/common.py','v196/history.py','v196/scarcity.py','v196/attribution.py')},
          development='Explicitly post-selected on reused validation and gap results. Prefix decomposition of V196 combined shows unstable first positions and top-ten membership. The contribution at boundaries 4–9 has a common direction on the early, late and D0→4 replays. Restrict changes to ranks 4–10 only, fixing the three leaders and membership. No coefficient adjusted.',
          rule='Use exactly the three V196 history options as before. Preserve the order of every row except rows initially ranked 4–10. Reorder those seven or fewer rows by the continuous adjusted scores with lexical item tie breaks.',
          gate='Positive D0–2 aggregate, D3 with 3 of 5 positive groups, D4, late, total and both weighted summaries vs V183. Inspect direct contact, D0→4 and censored histories. Historical dates reused for model selection.')
def edit(b,base,d):
    rank=np.arange(len(base))-np.repeat(b.starts,b.sizes)
    old=np.lexsort((b.d.item,-base,b.d.group))
    inside=(rank>=3)&(rank<10)
    take=old[inside]
    out={}
    for name,effect in zip(NAMES,d.values(),strict=True):
        scores=base[take]+effect[take]
        new=old.copy()
        new[inside]=take[np.lexsort((b.d.item[take],-scores,b.d.group[take]))]
        np.testing.assert_array_equal(new[~inside],old[~inside])
        result=np.empty(len(base),float)
        result[new]=-rank
        out[name]=result
    return out
def score(b,a,z):
    return edit(b,current(b,a,z)[0],changes(b,a))
def transfer():
    b,a,z,m,base,group=gap_data()
    ok=m.ideal>0
    ref=observe(b,m,ok,base)
    rows=[]
    for k,s in edit(b,base,changes(b,a)).items():
        v=observe(b,m,ok,s)
        np.testing.assert_array_equal(v[:,2:],ref[:,2:])
        rows.append(compare(k,ref,v,group))
    t=pd.DataFrame(rows)
    f=HISTORY.parent/'gap/full.csv'
    orig=pd.read_csv(f,float_precision='round_trip')
    orig=orig[~orig.model.isin(NAMES)]
    pd.concat([orig,t[orig.columns]],ignore_index=True).to_csv(f,index=False)
    t.to_csv(OUT/'gap.csv',index=False)
    print(t.to_string(index=False),flush=True)
if __name__=='__main__':
    trial('v196/interior.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
    transfer()
