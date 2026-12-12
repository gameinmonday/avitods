"""Preserve leading positions and top-ten membership proposed by the price signal."""
import numpy as np


def assemble(b, scores, shift, contact, choices):
    """Return explicit negative ranks. choices maps names to [leading places, votes].

    Keep the proposed prefix and top-ten set. Within each unconstrained band restore
    the existing order. Optional forecasts can approve extra movement at places 2–10
    or 4–10 without changing the new top-ten members or the new leading places.
    """
    assert scores.shape == shift.shape == b.d.item.shape
    pos = np.arange(len(scores),dtype=np.int32) - np.repeat(b.starts,b.sizes)
    before = np.lexsort((b.d.item, -scores, b.d.group))
    after = np.lexsort((b.d.item, -(scores+shift), b.d.group))
    old, full = np.empty_like(pos),np.empty_like(pos)
    old[before] = pos
    full[after] = pos
    def discounts(rank):
        return np.where(rank < 10,1./np.log2(2.+rank),0.)
    out = {}
    for h in sorted({value[0] for value in choices.values()}):
        assert 0 <= h < 10
        keys = np.where(full < h,full,np.where(full < 10,h,10))
        order = np.lexsort((old,keys,b.d.group))
        minimal = np.empty_like(pos)
        minimal[order] = pos
        assert np.array_equal(after[pos < h], order[pos < h])
        assert np.array_equal(full < 10, minimal < 10)
        need_prob = any(lead == h and 0 < votes < 4 for lead,votes in choices.values())
        if need_prob:
            assert contact.shape == (3,len(scores))
            extra = discounts(full) - discounts(minimal)
            probable = np.add.reduceat(contact*extra[None,:], b.starts,axis=1)
            approve = np.repeat((probable >= -1.e-15).sum(axis=0),b.sizes)
        for k,(lead,votes) in choices.items():
            if lead != h:
                continue
            assert 0 <= votes <= 4
            rank = full if votes == 0 else minimal if votes == 4 else np.where(approve >= votes,full,minimal)
            out[k] = -rank.astype(np.float64)
    return {k:out[k] for k in choices}


def apply(b, scores, offsets, contact, settings):
    grouped = {}
    for name,(offset,lead,votes) in settings.items():
        grouped.setdefault(offset,{})[name] = [lead,votes]
    result = {}
    for offset,choices in grouped.items():
        result.update(assemble(b,scores,offsets[offset],contact,choices))
    return {k:result[k] for k in settings}


def checks():
    from types import SimpleNamespace as NS
    rng = np.random.default_rng(236)
    sizes = rng.integers(1,40,130)
    n = sizes.sum()
    starts = sizes.cumsum()-sizes
    item = np.arange(n)-np.repeat(starts,sizes)
    groups = np.repeat(np.arange(len(sizes))*3,sizes)
    b = NS(starts=starts,sizes=sizes,d=NS(item=item,group=groups))
    s = rng.integers(-8,9,n)*.02
    shift = rng.integers(-1,2,n)*.10
    forecasts = rng.uniform(size=(3,n))
    policies = {(h,n):[h,n] for h in (0,1,3) for n in range(5)}
    results = assemble(b,s,shift,forecasts,policies)
    for start,length in zip(starts,sizes):
        ix = np.arange(start,start+length)
        old = sorted(ix,key=lambda i:-s[i])
        new = sorted(ix,key=lambda i:-s[i]-shift[i])
        discount = 1./np.log2(2.+np.arange(min(10,length)))
        for h in (0,1,3):
            minimal = new[:h]+[i for i in old if i in new[h:10]]+[i for i in old if i in new[10:]]
            expected = (forecasts[:,new[:10]]-forecasts[:,minimal[:10]])@discount
            for votes in range(5):
                selected = new if (expected >= -1.e-15).sum() >= votes else minimal
                got = sorted(ix,key=lambda i:-results[h,votes][i])
                assert got == selected


if __name__=="__main__":
    checks()
