"""Role- and model-level alternative prices. D0–2 only."""
from v235.encode import OUT, np, read
from v235.peers import features, diagnostics
from v235.parse import EXTRA, FAULT


def indicators(x):
    safe = (x.units > 0) & ~x.other_sku & ~x.different & ~x.award
    same = x.same_sku
    a = safe & x.by_sku.extra & same
    b = safe & (x.by_sku.under > 0)
    c = x.same_sku & x.award
    assert (a == diagnostics(x)["sku_matched"]).all()
    assert (b == diagnostics(x)["sku_alternatives"]).all()
    return a, b, c


def alternatives(x, seen):
    a, b, c = indicators(x)
    same = x.same_sku
    more = a & ~b
    less = b & ~a
    ordinary = (x.t["flags"] & (EXTRA|FAULT)) == 0
    local = .10*more - .10*less
    return dict(promotion=.10*more, penalty=-.10*less, local=local,
        explicit=local*same, ordinary=local*ordinary, unseen=local*~seen,
        merge=local+.10*c, agreed=(local+.10*c)*same,
        common=-.10*less*(x.by_sku.under >= 2),
        lowest=.10*(more | c) - .10*(b & same & ~a),
        margin=.10*(more & (x.by_sku.lose == 0))-.10*less,
        role=.10*more-.10*((x.by_role.under > 0) & ~x.award & ~x.other_sku & ~x.different & ~a))


def factory(b,a):
    x=features(b,a,read(b))
    result={}
    for k,v in alternatives(x,a[x.ix,8]>0).items():
        z=np.zeros(len(a))
        z[x.ix]=v
        result[k]=z
    return result


if __name__=="__main__":
    from v235.early import compare
    compare(factory,OUT,"confirm",dict(full=(0,10000), protected=(1,10), middle=(3,10)))
