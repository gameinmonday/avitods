"""V183 after reconstructing the masked V178 order and the V171 score gaps."""
from types import SimpleNamespace as NS
from v178 import stress as anchor
from v178.stress import ROOT,CUTS,replay,stress131,np,pd,json,patch,digest,write,edge
from v180.context import ordered
from v183.duplicate import shifts,WORDS,OUT as trial

OUT=ROOT/'results_v183/stress'
CANDIDATES=['copies','expensive']
NAMES=[*CANDIDATES,'v178']
REFS=['v178','v161','v150']
BRANCHES=[*CANDIDATES,*REFS,'intermittent']


def source():
    frame=anchor.source().rename(columns={'veto':'v178'})
    frame=frame.rename(columns={k:'archived_'+k for k in CANDIDATES if k in frame.columns})
    keys=['day','query_index','v109']
    observed=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip',usecols=keys+CANDIDATES)
    result=frame.merge(observed,on=keys,validate='1:1')
    assert len(result)==31292 and result.query_index.is_unique and result.columns.is_unique
    assert set(BRANCHES).issubset(result.columns)
    return result


class Duplicates(stress131.Attribution):
    def __radd__(self,v67):
        f=self.feed
        w=v67+(f.old[f.index]+f.delta)
        d=f.adjustments
        cut=CUTS[f.index]
        specific=f.cache[cut]['specific']
        shifts_at=f.penalties[cut]
        # Retain whole slates with either a V171 correction or a duplicate.
        # On all remaining slates all four rankings are identical to V161.
        active=np.logical_or.reduceat((specific!=0)|(shifts_at['expensive']!=0),f.b.starts)
        ix=np.flatnonzero(np.repeat(active,f.b.sizes))
        sizes=f.b.sizes[active]
        b=NS(sizes=sizes,starts=sizes.cumsum()-sizes,
             d=NS(item=f.b.d.item[ix],group=f.b.d.group[ix]))
        a=f.a[ix,:11].copy()
        a[(a[:,8]>0)&(a[:,10]<cut),8]=0
        assert not np.any((a[:,8]>0)&(specific[ix]!=0))
        base=w[ix]+d['v161'][ix]
        proposed=base+specific[ix]
        ranks=edge(b,a,base,proposed,f.heads[:,ix,:])['veto']
        scores=ordered(b,proposed,ranks)
        rank=np.arange(len(ix))-np.repeat(b.starts,sizes)
        def rerank(v):
            order=np.lexsort((b.d.item,-v,b.d.group))
            r=np.empty_like(v)
            r[order]=-rank
            return r
        if not f.votes:
            assert cut==0
            entire=w+d['v161']
            full=edge(f.b,f.a,entire,entire+specific,f.heads)['veto']
            np.testing.assert_array_equal(full[ix],ranks)
            np.testing.assert_array_equal(ordered(f.b,entire+specific,full)[ix],scores)
            np.testing.assert_array_equal(rerank(scores),ranks)
        counts=dict(day=int(f.day),rep=len(f.masks)-2,cutoff=cut,active=int(active.sum()))
        for name in NAMES:
            # Resolve ties before conversion to V109-relative scores, so the
            # addition in direct() cannot collapse one-ulp score differences.
            target=ranks if name=='v178' else rerank(scores+shifts_at[name][ix])
            update=d['v161'].copy()
            update[ix]=target-w[ix]
            np.testing.assert_allclose(w[ix]+update[ix],target,rtol=0,atol=1.e-11)
            d[name]=update
            if name=='v178':continue
            change=(target!=ranks)&((target>-10)|(ranks>-10))
            counts[name+'_top10']=int(np.logical_or.reduceat(change,b.starts).sum())
            counts[name+'_membership']=int(np.logical_or.reduceat((target>-10)!=(ranks>-10),b.starts).sum())
        f.votes.append(counts)
        return super().__radd__(v67)


class Transfer(replay.Transfer):
    def setup(self,b,a):
        self.penalties={}
        primary,_,extra=super().setup(b,a)
        day=np.load(ROOT/'cache/day_train.npy',mmap_mode='r')
        np.testing.assert_array_equal(b.d.rows,np.flatnonzero(day==int(self.day)))
        self.x=np.load(WORDS/'signatures_train.npy',mmap_mode='r')[b.d.rows,0]
        return primary,Duplicates(self),extra

    def calculate(self,horizon):
        values=super().calculate(horizon)
        a=self.a[:,:11].copy()
        hide=(a[:,8]>0)&(a[:,10]<horizon)
        a[hide,8]=0
        assert int(hide.sum())==self.transfer_counts[str(horizon)]['hidden']
        delta=shifts(self.b,a,self.x)
        coverage={}
        for key in CANDIDATES:
            x=delta[key]
            assert np.all((x<=0)&(x>=-.4))
            assert not np.any((a[:,8]>0)&(x!=0))
            if horizon:
                np.testing.assert_array_equal(x[~hide],self.penalties[0][key][~hide])
            x.setflags(write=False)
            coverage[key]=dict(rows=int((x!=0).sum()),queries=int(np.logical_or.reduceat(x!=0,self.b.starts).sum()))
        np.testing.assert_array_equal(delta['copies']!=0,delta['expensive']==-.4)
        if horizon==0:
            original=json.loads((trial/f'coverage_{self.day}.json').read_text())
            assert all(coverage[k]==original[k] for k in CANDIDATES)
        self.transfer_counts[str(horizon)]['penalties']=coverage
        self.penalties[horizon]={k:delta[k] for k in CANDIDATES}
        return values


def verify(name,table,keys):
    saved=replay.read(anchor.OUT,name)
    other=saved[saved.model=='veto'].sort_values(keys).reset_index(drop=True)
    actual=table[table.model=='v178'].copy()
    actual['model']='veto'
    if name in ['summary','actions']:
        actual=actual[actual[keys[-1]]!='v178']
    actual=actual[other.columns].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual,other,check_exact=False,rtol=0,atol=2e-13,check_dtype=False)
    print('verified V178 veto',name,len(other),flush=True)


def record(path,value):
    if path==OUT/'recipe.json':
        paths=['v178/edge.py','v178/stress.py','v180/context.py','v41/template.py','v183/duplicate.py','v183/stress.py']
        value['source_sha256'].update({p:digest(ROOT/p) for p in paths})
        value.update(controls=['v178'],refs=REFS)
        value['checks']=('Use V41 exact signatures in original row order. Cache both penalties once per day and cutoff '
            'after censoring previous views. Recompute V161 and V171 and then V178 veto at each pass, '
            'restore the V171 score gaps, add the two penalties separately. Validate full per-query scores '
            'and V178 archived NDCG, direct actions and individual masks.')
    if path==OUT/'masks.json':
        assert value==json.loads((anchor.OUT/'masks.json').read_text())
    write(path,value)


def main():
    with patch.object(replay.previous,'REFS',REFS),patch.multiple(replay,OUT=OUT,CANDIDATES=CANDIDATES,
            NAMES=NAMES,BRANCHES=BRANCHES,Transfer=Transfer,source=source,verify=verify,write=record):
        replay.main()


if __name__=='__main__':main()
