"""Replay the V183 paired D3–4 history masks and recompute V194 after censoring views."""
from types import SimpleNamespace as NS
from v183 import stress as parent
from v183.stress import ROOT,CUTS,replay,stress131,np,pd,json,patch,digest,write,edge,ordered
from v194.compare_views import changes,OUT as trial

OUT=ROOT/'results_v194/stress'
CANDIDATES=['following']
NAMES=[*CANDIDATES,'v178']
REFS=['v183','v161','v150']
BRANCHES=[*NAMES,*REFS,'intermittent']

def source():
    f=parent.source().rename(columns={'expensive':'v183'})
    keys=['day','query_index','v109']
    new=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip',usecols=keys+CANDIDATES)
    result=f.merge(new,on=keys,validate='1:1')
    assert len(result)==31292 and result.query_index.is_unique and result.columns.is_unique
    assert set(BRANCHES).issubset(result.columns)
    return result

class Score(stress131.Attribution):
    def __radd__(self,v67):
        f=self.feed
        w=v67+(f.old[f.index]+f.delta)
        d=f.adjustments
        cut=CUTS[f.index]
        specific=f.cache[cut]['specific']
        duplicates=f.penalties[cut]['expensive']
        change=f.effect[cut]
        active=np.logical_or.reduceat((specific!=0)|(duplicates!=0)|(change!=0),f.b.starts)
        ix=np.flatnonzero(np.repeat(active,f.b.sizes))
        sizes=f.b.sizes[active]
        b=NS(sizes=sizes,starts=sizes.cumsum()-sizes,d=NS(item=f.b.d.item[ix],group=f.b.d.group[ix]))
        a=f.a[ix,:11].copy()
        a[(a[:,8]>0)&(a[:,10]<cut),8]=0
        assert np.all(a[change[ix]!=0,8]>0)
        base=w[ix]+d['v161'][ix]
        proposed=base+specific[ix]
        before=edge(b,a,base,proposed,f.heads[:,ix,:])['veto']
        scale=ordered(b,proposed,before)
        scores=scale+duplicates[ix]
        rank=np.arange(len(ix))-np.repeat(b.starts,sizes)
        def rerank(v):
            order=np.lexsort((b.d.item,-v,b.d.group))
            r=np.empty_like(v)
            r[order]=-rank
            return r
        targets=dict(v178=before,v183=rerank(scores),following=rerank(scores+change[ix]))
        if not f.votes:
            assert cut==0
            entire=w+d['v161']
            full=edge(f.b,f.a,entire,entire+specific,f.heads)['veto']
            np.testing.assert_array_equal(full[ix],before)
            np.testing.assert_array_equal(ordered(f.b,entire+specific,full)[ix],scale)
        for k,r in targets.items():
            delta=d['v161'].copy()
            delta[ix]=r-w[ix]
            np.testing.assert_allclose(w[ix]+delta[ix],r,rtol=0,atol=1.e-11)
            d[k]=delta
        left,right=targets['v183'],targets['following']
        diff=np.logical_or.reduceat((left!=right)&((left>-10)|(right>-10)),b.starts)
        assert not np.any(diff&~np.logical_or.reduceat(change[ix]!=0,b.starts))
        f.votes.append(dict(day=int(f.day),rep=len(f.masks)-2,cutoff=cut,active=int(active.sum()),
                            edits=int(np.count_nonzero(change)),top10=int(diff.sum())))
        return super().__radd__(v67)

class Transfer(parent.Transfer):
    def setup(self,b,a):
        self.effect={}
        primary,_,extra=super().setup(b,a)
        return primary,Score(self),extra
    def calculate(self,horizon):
        vals=super().calculate(horizon)
        a=self.a.copy()
        hide=(a[:,8]>0)&(a[:,10]<horizon)
        a[hide,8]=0
        v=changes(self.b,a)['following']
        assert np.all((v==.18)|(v==0)) and not v[(a[:,8]==0)|hide].any()
        if horizon:
            assert not np.any((v>0)&(self.effect[0]==0))
        else:
            assert np.count_nonzero(v)==json.loads((trial/f'coverage_{self.day}.json').read_text())['following']['rows']
        v.setflags(write=False)
        self.effect[horizon]=v
        return vals

def verify(name,table,keys):
    old=replay.read(parent.OUT,name)
    a=table[table.model=='v178'].copy()
    a['model']='expensive'
    z=old[old.model=='expensive'].copy()
    if name in ['summary','actions']:
        ref=keys[-1]
        a=a[a[ref]=='v183'].copy()
        z=z[z[ref]=='v178'].copy()
        np.testing.assert_allclose(a.delta if name=='summary' else a.contact_gain,
                                  -z.delta if name=='summary' else -z.contact_gain,rtol=0,atol=2e-13)
        if name=='summary':
            np.testing.assert_allclose(a.ndcg,z.reference,rtol=0,atol=2e-13)
            np.testing.assert_allclose(a.reference,z.ndcg,rtol=0,atol=2e-13)
            np.testing.assert_allclose(a.weighted_delta,-z.weighted_delta,rtol=0,atol=2e-13)
        else:
            for k in ['open_gain','open_slots','contact_slots']:
                np.testing.assert_allclose(a[k],-z[k],rtol=0,atol=2e-13)
    else:
        np.testing.assert_allclose(a.vs_v183,-z.vs_v178,rtol=0,atol=2e-13)
    print('V183 against V178 verified',name,len(z),flush=True)

def record(path,value):
    if path==OUT/'recipe.json':
        paths=['v178/edge.py','v180/context.py','v183/duplicate.py','v183/stress.py','v194/stress.py','v194/compare_views.py','v194/interval.py']
        value['source_sha256'].update({p:digest(ROOT/p) for p in paths})
        value.update(controls=['v178'],refs=REFS)
        value['checks']=('Recalculate the interval using visible item views only. Additional category lags have no influence on following. '
            'Restore continuous V178, then add V183 and V194. Verify all eligible full-history slates and V183 versus V178 '
            'at each censoring horizon, including direct gains, counts and paired replicate effects.')
    if path==OUT/'masks.json':assert value==json.loads((parent.OUT/'masks.json').read_text())
    write(path,value)

def main():
    with patch.object(replay.previous,'REFS',REFS),patch.multiple(replay,OUT=OUT,CANDIDATES=CANDIDATES,
            NAMES=NAMES,BRANCHES=BRANCHES,Transfer=Transfer,source=source,verify=verify,write=record):
        replay.main()

if __name__=='__main__':main()
