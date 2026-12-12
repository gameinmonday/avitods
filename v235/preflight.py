"""Compare competing explanations of residual gain on D0–2 only."""
from v235.encode import OUT, np, read
from v235.peers import features, diagnostics


def candidates(x):
    v = diagnostics(x)
    strong = v["award_reliable"]
    condition = v["award_same_sku"] | v["sku_matched"]
    close = v["role_alternatives"]
    lost = v["role_disadvantaged"]
    return dict(
        trusted=.10*strong,
        family=.10*v["award_same_family"],
        matched=.10*condition,
        counter=.10*condition-.10*v["sku_conflict"],
        costly=-.10*close,
        cheaper=.10*v["role_undercut"],
        quantity=-.10*lost,
        equal=-.10*v["role_identical"],
        selected=.075*strong-.075*close,
        score=.075*strong-.075*close-.05*lost,
        local=.10*v["sku_matched"]-.10*v["sku_alternatives"],
        clean=.10*v["role_cheap"]-.10*lost,
    )


def factory(b,a):
    x=features(b,a,read(b))
    result={}
    for k,v in candidates(x).items():
        z=np.zeros(len(a))
        z[x.ix]=v
        result[k]=z
    return result


if __name__=="__main__":
    from v235.early import compare
    compare(factory,OUT,"preflight")
