"""Temporal invariance fixtures and paired results for V103."""
from unittest.mock import patch
from types import SimpleNamespace as NS
import json
from v103.progression import scores,OUT,NAMES,write,np
from v103 import transition as tr
from v20 import recent
def example(age,day,changed=False):
    n=len(age)
    g=np.repeat(np.arange(n),5)
    rows=np.arange(len(g))
    b=NS(starts=np.arange(n)*5,sizes=np.full(n,5),d=NS(name='test',group=g,rows=rows))
    item=np.array([[1,2,3,4,5],[1,2,3,6,7],[1,2,3,8,9]])[:n].ravel()
    a=np.zeros((len(g),17))
    a[:,2]=np.repeat(np.array(age)/86400,5)
    a[:,1]=[10,20,30,40,50]*n
    a[:,16]=.5
    q=np.repeat([1,1+int(changed),2][:n],5)
    def load(f,**kw):
        if f.name=='day_test.npy':return np.repeat(day,5)
        if f.name=='test_query.npy':return q
        raise ValueError(f)
    with patch.object(tr,'keys',return_value=item),patch.object(recent,'keys',return_value=item),patch.object(np,'load',side_effect=load):
        return scores(b,a)
def main():
    x=example([10.,70.],[8,8]);y=example([10.,70.,95.],[8,8,8])
    for k in NAMES:
        np.testing.assert_array_equal(x[k],y[k][:10])
        assert not x[k][:5].any()
        assert x[k][5:].any()
    assert x['paging'][5:8].max()<0 and not x['paging'][8:].any()
    assert not example([10.,70.],[8,8],True)['paging'].any()
    for age,day in [([10.,10.],[8,8]),([10.,70.],[8,9]),([10.,2200.],[8,8])]:
        for shift in example(age,day).values():assert not shift.any()
    outcomes=json.loads((OUT/'against_v81.json').read_text())
    test=json.loads((OUT/'coverage_test.json').read_text())
    summary={}
    for k in NAMES:
        x=outcomes[k]
        passed=all(x[w][m]['mean']>0 for w in ('all','late') for m in ('vs_v81','weighted_vs_v81'))
        passed&=x['early']['vs_v81']['mean']>0 and x['fold_wins']>=3 and min(x['days'][d]['vs_v81']['mean'] for d in ('3','4'))>0
        summary[k]=dict(passed=passed,active_test_searches=sum(d[k]['active_searches'] for d in test.values()),
                        active_test_rows=sum(d[k]['active_items'] for d in test.values()),five_day=x['all']['candidate'],delta=x['all']['vs_v81'],
                        late=x['late']['vs_v81'],weighted_late=x['late']['weighted_vs_v81'])
    print(json.dumps(summary,indent=2))
    write(OUT/'checks.json',dict(temporal_fixtures=True,results=summary))
if __name__=='__main__':main()
