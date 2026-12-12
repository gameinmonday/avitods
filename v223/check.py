"""Artificial slates. Compare the vectorised rival search with exhaustive matching."""
from types import SimpleNamespace
from v223.context import rivals, observations
from v223.measures import check, measure, MULTIPLE, np


def slates():
    check()
    titles = ["32 ГБ", "64gb", "64 ГБ", "128 gb", "1 кг", "1 шт", "SSD 8 GB + 256 GB",
              "Нет", "128 гб", "256 гб", "256 гб", "512 гб", "512 гб", "Для телефона"]
    kinds = np.dtype([("kind", "u1"), ("value", "<f4"), ("flags", "u1")])
    data = np.zeros((len(titles), 2), dtype=kinds)
    data[:, 1] = [measure(x, 97) for x in titles]
    data[8:, 0] = measure("Телефон 256 гб", 97)
    price = np.array([3, 5, 6, 4, 1, 1, 1, 9, 20, 10, 5, 30, 0, 10], float)
    n = np.array([8, 6])
    g = np.repeat([3, 15], n)
    b = SimpleNamespace(starts=n.cumsum()-n, sizes=n, d=SimpleNamespace(group=g))
    count, distinct, med, typical, rate, smaller, larger = rivals(b, price, data)
    k, v, f = (data[key][:, 1] for key in ["kind", "value", "flags"])
    ok = (price > 0) & (k > 0) & ((f & MULTIPLE) == 0)
    for i in np.flatnonzero(ok):
        candidates = ok & (k == k[i]) & (g == g[i])
        assert count[i] == candidates.sum() and distinct[i] == len(set(v[candidates]))
        assert med[i] == np.median(price[candidates]) and typical[i] == np.median(v[candidates])
        assert rate[i] == np.median(price[candidates] / v[candidates])
        assert smaller[i] == max(price[candidates & (v < v[i])], default=0.)
        assert larger[i] == min(price[candidates & (v > v[i])], default=np.inf)
    flags = observations(b, price, data)
    for label, ix in {"bulk_dominated": [1, 2], "bulk_dominates": [3], "multiple": [6],
                      "identical": [9, 10], "conflict_with_choice": [8, 11, 12],
                      "unstated_when_requested": [13]}.items():
        np.testing.assert_array_equal(np.flatnonzero(flags[label]), ix)


if __name__ == "__main__":
    slates()
