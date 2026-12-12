"""Residual checks on D0–2 only, with the V225 score scale."""
from unittest.mock import patch
from v194.common import analyze
from v233.base import current
from v235.encode import OUT, read, np
from v235.peers import features, diagnostics, checks
from v223.rule import effects


def study(r, b, a):
    assert b.d.name in ["0","1","2"]
    attrs = features(b, a, read(b))
    earlier = effects(b, a)
    np.testing.assert_array_equal(attrs.award, earlier["memory"][attrs.ix] > 0)
    before = earlier["union"][attrs.ix] > 0
    np.testing.assert_array_equal(attrs.extra, before & (attrs.t["prior"] > 0) & ~attrs.award)
    marks = np.zeros(len(a), bool)
    for key, mask in diagnostics(attrs).items():
        marks[attrs.ix] = mask
        r.add(key, marks)


if __name__ == "__main__":
    checks()
    with patch("v194.common.current", side_effect=lambda b,a,z: (current(b,a,z),)):
        analyze(OUT, study, 24)
