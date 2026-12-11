"""Protect possible contact intent when reducing the score for a templated offer."""
from v10.tiny_contacts import probabilities
from v45.catalog import variants as catalog
from v41.template import variants as template
from v42.returning import ROOT,np,experiment
from evaluate import standardize_by_query
OUT=ROOT/'results_v46/protect'
SPEC={'primary':'protected','alternatives':['guard_only','template_guard'],
      'motivation':'V41 templates strongly hurt historical contact queries despite the overall gain. The V45 effect is more stable but still negative in that subset. Use pre-existing tiny model contact class probability as a soft exemption.',
      'rule':'Protect when both contact probability and contact conditional on opening are strong within a search. Extra safeguard on searches with unusually high absolute contact odds. Primary combines independent catalogue and looser template votes only for lower-risk offers.',
      'gate':'Compare against V40 and V45, require pooled and both late dates positive, D3 3+ wins and positive V11 late. Report contact subset separately.'}
def variants(b,a,base):
    cat=catalog(b,a,base)['catalog']
    full=template(b,a,base)['global_only']
    p=probabilities(b.d)
    p3=np.maximum(p[:,2].astype(float),1e-9)
    conditional=np.log(p3)-np.log(np.maximum(p[:,1].astype(float),1e-8))
    conf=standardize_by_query(b.d.group,conditional)
    absolute=standardize_by_query(b.d.group,np.log(p3))
    guard=np.interp(.55*conf+.45*absolute,[0,.7,1.5,2.2],[0,.10,.6,.92])
    high=np.interp(conditional,[-3.5,-3.,-2.25,-1.5],[0,.1,.4,.78])
    strength=(1.-guard)*(1.-high)
    return dict(protected=(.7*cat+.30*full)*strength,guard_only=cat*strength,template_guard=full*strength)
def against45(out,names):
    import pandas as pd,json
    from v19.bench import write,details
    rows=pd.read_csv(out/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(ROOT/'results_v45/catalog/per_query.csv.gz',float_precision='round_trip',usecols=['query_index','catalog']).rename(columns={'catalog':'v45'})
    x=rows.merge(ref,how='left',on='query_index',validate='1:1')
    assert len(x)==31292 and x.v45.notna().all()
    results={}
    for name in names:
        d=details(x.drop(columns='v15').rename(columns={'v45':'v15',name:'candidate'}))
        results[name]=json.loads(json.dumps(d).replace('v15','v45'))
        print(name,'v45', [round(s['vs_v15']['mean']*1e6) for s in d['days'].values()],d['fold_wins'],*[round(d[k]['vs_v15']['mean']*1e6) for k in ('all','late','contacts')])
    write(out/'against_v45.json',results)
if __name__=='__main__':
    experiment('v46/protect.py',SPEC,variants,OUT)
    against45(OUT,['protected','guard_only','template_guard'])
