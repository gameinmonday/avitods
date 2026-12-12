"""D0–2 only. The cache is for the follow-up early NDCG check, never inference."""
from unittest.mock import patch
from v194.common import analyze
from v210.against import current
from v223.context import np, OUT, read, observations


def study(r, b, a):
    assert 0 <= int(b.d.name) <= 2
    np.save(OUT / f"early_base{b.d.name}.npy", r.s)
    rows = read(b)
    for k, x in observations(b, a[:, 1].astype(float), rows).items():
        r.add(k, x)


if __name__ == "__main__":
    with patch("v194.common.current", side_effect=lambda b, a, z: (current(b, a, z),)):
        analyze(OUT, study, limit=30)
