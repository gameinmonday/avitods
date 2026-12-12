"""Restrict promotion into places 2–3 of V240. Keep the V235 penalty unchanged."""
from types import SimpleNamespace as NS
import numpy as np

NAMES = ["withdraw", "cap", "broad", "review"]


def ranks(b,s):
    order = np.lexsort((b.d.item,-s,b.d.group))
    rank = np.empty(len(s),dtype=int)
    rank[order] = np.arange(len(s))-np.repeat(b.starts,b.sizes)
    return rank


def stages(b,s,demand,prob):
    """Zero-based ranks before the V235 adjustment, including the unmodified V240."""
    assert s.shape == demand.shape == b.d.item.shape
    assert np.isin(demand,[0.,.10,-.10]).all()
    assert prob.shape == (3,len(s),3)
    start = np.repeat(b.starts,b.sizes)
    original = ranks(b,s)
    middle = np.flatnonzero((original>0)&(original<10))
    values,items,g = s[middle],b.d.item[middle],b.d.group[middle]
    # The rank numbers for the sorted rows of each display's positions 2 to 10.
    slot = (np.arange(len(s))-start)
    places = slot[(slot>0)&(slot<10)]
    def rerank(delta):
        target = original.copy()
        order = np.lexsort((items,-(values+delta[middle]),g))
        target[middle[order]] = places
        return target
    full = rerank(demand)
    visitors = (full<3)&(original>=3)&(demand>0)
    # Withdraw only these entrants' own +0.10 once. A different entrant can replace one.
    withdrawn = rerank(np.where(visitors,0.,demand))
    def constrained(permit):
        first = rerank(np.where((demand>0)&~permit,0.,demand))
        # Choose the leading three without these bonuses. Keep the original V240
        # price order of the remaining members of positions 4–10.
        key = np.minimum(first[middle],3)
        order = np.lexsort((full[middle],key,g))
        result = original.copy()
        result[middle[order]] = places
        assert np.array_equal(result<3,first<3)
        return result
    cap = constrained(original<3)
    broad = constrained(np.zeros(len(s),bool))
    def discount(r):
        return np.where(r<10,1./np.log2(2.+r),0.)
    effect = discount(full)-discount(cap)
    gain = np.add.reduceat(prob[:,:,2]*effect[None,:],b.starts,axis=1)
    votes = (gain >= -1.e-15).sum(axis=0)
    review = np.where(np.repeat(votes>=2,b.sizes),full,cap)
    methods = dict(withdraw=withdrawn,cap=cap,broad=broad,review=review)
    for r in methods.values():
        np.testing.assert_array_equal(r[(original==0)|(original>=10)],
                                      original[(original==0)|(original>=10)])
    return NS(old=original,full=full,methods=methods,visitors=visitors,votes=votes)


def predictions(b,s,demand,penalty,prob,ordered,verify=False):
    """Use exactly the V248 score scale. Return candidates, baseline and audit metadata."""
    assert penalty.shape == s.shape and np.isin(penalty,[0.,-.10]).all()
    state = stages(b,s,demand,prob)
    first = ordered(b,s,-state.full)
    start = np.repeat(b.starts,b.sizes)
    values = np.empty_like(first)
    values[start+state.full] = first
    answers = {}
    for name,r in state.methods.items():
        updated = values[start+r]
        if verify:
            np.testing.assert_array_equal(updated,ordered(b,s,-r))
        answers[name] = updated+penalty
    return answers,first+penalty,state


def checks():
    rng = np.random.default_rng(258)
    sizes = rng.integers(1,35,200)
    starts = sizes.cumsum()-sizes
    items = np.concatenate([rng.permutation(n) for n in sizes])
    group = np.repeat(np.arange(len(sizes))*7,sizes)
    b = NS(d=NS(item=items,group=group),starts=starts,sizes=sizes)
    s = .025*rng.integers(-7,8,len(items))
    d = .10*rng.integers(-1,2,len(items))
    prob = rng.uniform(size=(3,len(items),3))
    prob /= prob.sum(axis=2,keepdims=True)
    state = stages(b,s,d,prob)
    for begin,n in zip(starts,sizes):
        ix = np.arange(begin,begin+n)
        def by(v,rows):
            return sorted(rows,key=lambda i:(-v[i],items[i]))
        old = by(s,ix)
        full = old[:1]+by(s+d,old[1:10])+old[10:]
        assert sorted(ix,key=lambda i:state.full[i])==full
        temp = d.copy()
        for i in full[:3]:
            if i not in old[:3] and temp[i]>0:
                temp[i] = 0.
        wanted = dict(withdraw=old[:1]+by(s+temp,old[1:10])+old[10:])
        for label in ["cap","broad"]:
            temp = d.copy()
            for i in old[1:10]:
                if label=="broad" or i not in old[:3]:
                    temp[i]=min(temp[i],0.)
            prefix = old[:1]+by(s+temp,old[1:10])[:2]
            wanted[label] = prefix+[i for i in full if i not in prefix]
        count = min(n,10)
        p = prob[:,full[:count],2]-prob[:,wanted["cap"][:count],2]
        score = p@(1./np.log2(2.+np.arange(count)))
        wanted["review"] = full if (score>=-1.e-15).sum()>=2 else wanted["cap"]
        for key,r in state.methods.items():
            assert sorted(ix,key=lambda i:r[i])==wanted[key]


if __name__=="__main__":
    checks()
