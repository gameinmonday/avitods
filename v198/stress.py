"""Replay a post-V183 rule on held-out days 3 and 4 with fixed V118 history masks."""
from types import SimpleNamespace as NS
from v183 import stress as prior
from v183.stress import ROOT,CUTS,replay,stress131,np,pd,json,patch,digest,write,edge,ordered
from v198.policy import Policy

def run(policy):
    out=ROOT/f'results_v{policy.num}/stress'
    candidates=policy.names
    names=[*candidates,'v183']
    refs=['v183',*prior.REFS]
    # The V131 direct attribution evaluates a pair of branches at a time.
    branches=[*candidates,*refs,*(['v146'] if len(candidates)%2==0 else []),'intermittent']
    assert len(set(branches))==len(branches) and len(branches)%2==0

    def source():
        frame=prior.source().rename(columns={'expensive':'v183'})
        frame=frame.rename(columns={k:'prior_'+k for k in candidates if k in frame.columns})
        keys=['day','query_index','v109']
        observed=pd.read_csv(policy.trial/'per_query.csv.gz',float_precision='round_trip',usecols=keys+candidates)
        result=frame.merge(observed,on=keys,validate='1:1')
        assert len(result)==31292 and result.query_index.is_unique and result.columns.is_unique
        assert set(branches).issubset(result.columns)
        return result

    class Second(stress131.Attribution):
        def __radd__(self,v67):
            f=self.feed
            w=v67+(f.old[f.index]+f.delta)
            d=f.adjustments
            cut=CUTS[f.index]
            specific=f.cache[cut]['specific']
            expensive=f.penalties[cut]['expensive']
            context,take=f.prepared[cut]
            # Inactive slates are exactly V161 for every ranking in this calculation.
            active=np.logical_or.reduceat((specific!=0)|(expensive!=0)|take,f.b.starts)
            ix=np.flatnonzero(np.repeat(active,f.b.sizes))
            sizes=f.b.sizes[active]
            b=NS(sizes=sizes,starts=sizes.cumsum()-sizes,
                 d=NS(item=f.b.d.item[ix],group=f.b.d.group[ix],rows=f.b.d.rows[ix],name=f.b.d.name))
            a=f.a[ix].copy()
            a[(a[:,8]>0)&(a[:,10]<cut),8]=0
            assert not np.any((a[:,8]>0)&(specific[ix]!=0))
            base=w[ix]+d['v161'][ix]
            proposed=base+specific[ix]
            heads=f.heads[:,ix,:]
            v178=edge(b,a,base,proposed,heads)['veto']
            v183=ordered(b,proposed,v178)+expensive[ix]
            rank=np.arange(len(ix))-np.repeat(b.starts,sizes)
            def rerank(v):
                order=np.lexsort((b.d.item,-v,b.d.group))
                r=np.empty_like(v)
                r[order]=-rank
                return r
            original=rerank(v183)
            scores=policy.predict(b,a,v183,context,heads,ix)
            assert list(scores)==candidates
            if not f.votes:
                assert cut==0
                entire=w+d['v161']
                full=edge(f.b,f.a,entire,entire+specific,f.heads)['veto']
                np.testing.assert_array_equal(full[ix],v178)
                pristine=ordered(f.b,entire+specific,full)+expensive
                np.testing.assert_array_equal(pristine[ix],v183)
                all_scores=policy.predict(f.b,f.a,pristine,context,f.heads,np.arange(len(w)))
                for k,v in all_scores.items():np.testing.assert_array_equal(v[ix],scores[k])
            counts=dict(day=int(f.day),rep=len(f.masks)-2,cutoff=cut,active=int(active.sum()))
            scores.update(v183=original,v178=v178)
            for name,target in scores.items():
                if name in candidates and not policy.returns_ranks:target=rerank(target)
                update=d['v161'].copy()
                update[ix]=target-w[ix]
                np.testing.assert_allclose(w[ix]+update[ix],target,rtol=0,atol=1.e-11)
                d[name]=update
                if name not in candidates:continue
                change=(target!=original)&((target>-10)|(original>-10))
                membership=(target>-10)!=(original>-10)
                if policy.preserve_ten:assert not membership.any()
                counts[name+'_top10']=int(np.logical_or.reduceat(change,b.starts).sum())
                counts[name+'_membership']=int(np.logical_or.reduceat(membership,b.starts).sum())
            f.votes.append(counts)
            return super().__radd__(v67)

    class Transfer(prior.Transfer):
        def setup(self,b,a):
            self.prepared={}
            primary,_,extra=super().setup(b,a)
            return primary,Second(self),extra
        def calculate(self,horizon):
            values=super().calculate(horizon)
            a=self.a.copy()
            a[(a[:,8]>0)&(a[:,10]<horizon),8]=0
            state=policy.prepare(self.b,a,horizon)
            self.prepared[horizon]=state
            self.transfer_counts[str(horizon)]['affected_rows']=int(state[1].sum())
            return values

    def verify(name,table,keys):
        saved=replay.read(prior.OUT,name)
        other=saved[saved.model=='expensive'].sort_values(keys).reset_index(drop=True)
        actual=table[table.model=='v183'].copy()
        actual['model']='expensive'
        if name in ['summary','actions']:
            actual=actual[actual[keys[-1]]!='v183']
        actual=actual[other.columns].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual,other,check_exact=False,rtol=0,atol=2e-13,check_dtype=False)
        print('verified V183',name,len(other),flush=True)

    def record(path,value):
        if path==out/'recipe.json':
            paths=['v178/edge.py','v178/stress.py','v180/context.py','v41/template.py','v183/duplicate.py',
                   'v183/stress.py','v198/stress.py',*policy.sources]
            value['source_sha256'].update({p:digest(ROOT/p) for p in paths})
            value.update(controls=['v183'],refs=refs,preserve_ten=policy.preserve_ten)
            value['checks']=('Rebuild V183 and candidate adjustments on each censored history. Check all original '
                'per-query scores and V183 archived NDCG, direct actions and individual masks. Check all active '
                'slates against the full prediction without masking. Masks are paired repeats, not extra samples.')
        if path==out/'masks.json':assert value==json.loads((prior.OUT/'masks.json').read_text())
        write(path,value)
    with patch.object(replay.previous,'REFS',refs),patch.multiple(replay,OUT=out,CANDIDATES=candidates,
            NAMES=names,BRANCHES=branches,Transfer=Transfer,source=source,verify=verify,write=record):
        replay.main()

if __name__=='__main__':run(Policy())
