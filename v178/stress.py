"""Re-evaluate the V178 membership gate after each V161/V171 history perturbation."""
from types import SimpleNamespace as NS
from v176 import stress as replay
from v176.stress import ROOT,CUTS,original,stress131,np,pd,json,patch,digest,write
from v178.edge import edge,NAMES as CANDIDATES,OUT as trial

OUT=ROOT/'results_v178/stress'
NAMES=CANDIDATES+original.NAMES
BRANCHES=[*NAMES,*replay.REFS,'intermittent']


def source():
    # The upstream stack may already contain unrelated branches named veto/protect.
    frame=original.source()
    frame=frame.rename(columns={k:'archived_'+k for k in CANDIDATES if k in frame.columns})
    keys=['day','query_index','v109']
    observed=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip',usecols=keys+CANDIDATES)
    result=frame.merge(observed,on=keys,validate='1:1')
    assert len(result)==31292 and result.query_index.is_unique
    assert set(BRANCHES).issubset(result.columns)
    expected=observed.set_index('query_index').loc[result.query_index,CANDIDATES]
    np.testing.assert_array_equal(result[CANDIDATES].to_numpy(),expected.to_numpy())
    return result


class Membership(stress131.Attribution):
    def __radd__(self,v67):
        f=self.feed
        w=v67+(f.old[f.index]+f.delta)
        d=f.adjustments
        base=w+d['v161']
        cut=CUTS[f.index]
        specific=f.cache[cut]['specific']
        proposed=base+specific
        # Drop only entire slates where the proposed score already equals the base.
        # In this case any pin or membership decision preserves its original order.
        active=np.logical_or.reduceat(specific!=0,f.b.starts)
        ix=np.flatnonzero(np.repeat(active,f.b.sizes))
        sizes=f.b.sizes[active]
        b=NS(sizes=sizes,starts=sizes.cumsum()-sizes,
             d=NS(item=f.b.d.item[ix],group=f.b.d.group[ix]))
        a=f.a[ix,:11].copy()
        hide=(a[:,8]>0)&(a[:,10]<cut)
        a[hide,8]=0
        assert not np.any((a[:,8]>0)&(a[:,10]<cut))
        assert not np.any((a[:,8]>0)&(specific[ix]!=0))
        results=edge(b,a,base[ix],proposed[ix],f.heads[:,ix,:])
        assert list(results)==CANDIDATES
        if not f.votes:
            assert cut==0
            full=edge(f.b,f.a,base,proposed,f.heads)
            for name in CANDIDATES:
                np.testing.assert_array_equal(results[name],full[name][ix])
                # Cross-check the active-slate optimization on the untouched groups too.
                order=np.lexsort((f.b.d.item,-base,f.b.d.group))
                ranks=np.empty(len(order),int)
                ranks[order]=np.arange(len(order))-np.repeat(f.b.starts,f.b.sizes)
                inactive=np.repeat(~active,f.b.sizes)
                np.testing.assert_array_equal(full[name][inactive],-ranks[inactive])
        old_order=np.lexsort((b.d.item,-base[ix],b.d.group))
        rank=np.arange(len(ix))-np.repeat(b.starts,sizes)
        before=np.empty(len(ix),int)
        before[old_order]=rank
        pin=(before==0)&(a[:,8]>0)
        counts=dict(day=int(f.day),rep=len(f.masks)-2,cutoff=cut,active=int(active.sum()),
                    pinned_winners=int(pin.sum()),hidden_in_active=int(hide.sum()))
        changed={}
        for k,v in results.items():
            assert np.all(v[pin]==0)
            after=-v
            np.testing.assert_array_equal(np.add.reduceat((after<10).astype(int),b.starts),np.minimum(sizes,10))
            movement=(after<10)!=(before<10)
            changed[k]=np.logical_or.reduceat(movement,b.starts)
            counts[k]=int(changed[k].sum())
            counts[k+'_top10']=int(np.logical_or.reduceat((after!=before)&((after<10)|(before<10)),b.starts).sum())
            # V178 returns complete negative ranks. V131 attribution expects score
            # differences relative to V109, not differences relative to V161.
            update=d['v161'].copy()
            update[ix]=v-w[ix]
            np.testing.assert_allclose(w[ix]+update[ix],v,rtol=0,atol=1.e-11)
            d[k]=update
        assert not np.any(changed['protect']&~changed['border'])
        assert not np.any(changed['border']&~changed['veto'])
        f.votes.append(counts)
        return super().__radd__(v67)


class Transfer(replay.Transfer):
    def setup(self,b,a):
        primary,_,extra=super().setup(b,a)
        return primary,Membership(self),extra


def record(path,value):
    if path==OUT/'recipe.json':
        paths=['v178/edge.py','v178/stress.py','v176/guard.py']
        value['source_sha256'].update({p:digest(ROOT/p) for p in paths})
        value['checks']=('Recompute V171 specific under each item-view cutoff and the V161 base under every mask. '
            'Rebuild V178 ranks on complete active slates, checking the optimization against all original ranks. '
            'Remove censored item views before pinning the winner. V6 heads fixed. Check nested membership changes, '
            'all original per-query NDCGs and archived V171 scenario means, actions and paired mask effects. '
            'In votes.csv columns named after candidates count changed top-ten memberships; *_top10 includes rerankings.')
    write(path,value)


def main():
    # V176 and V178 share the same V171 controls and V161/V150 references.
    # Only the score observer, candidate names and output location change.
    with patch.multiple(replay,OUT=OUT,CANDIDATES=CANDIDATES,NAMES=NAMES,BRANCHES=BRANCHES,
                        Transfer=Transfer,source=source,write=record):
        replay.main()


if __name__=='__main__':
    main()
