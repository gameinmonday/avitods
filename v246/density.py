"""Measure local pCTR spacing and within-query breaks with no fitted inputs."""
import numpy as np


def signals(b, a):
    p = a[:, 0].astype(float)
    sizes, starts = b.sizes, b.starts
    n = np.repeat(sizes, sizes)
    ix = np.lexsort((b.d.item, p, b.d.group))
    q = np.repeat(np.arange(len(sizes)), sizes)
    rank = np.arange(len(ix)) - starts[q]
    ascending = p[ix]
    # The gap on each side relative to the local level and to the range of its slate.
    z = np.arcsinh(ascending / .08)
    lo = z[starts[q]]
    hi = z[starts[q]+n-1]
    distance = hi - lo
    after = np.where(rank < n-1, np.roll(z, -1) - z, 0.)
    before = np.where(rank > 0, z - np.roll(z, 1), 0.)
    assert min(after.min(), before.min()) >= 0
    before_k = z - z[np.maximum(np.arange(len(n))-3, starts[q])]
    after_k = z[np.minimum(np.arange(len(n))+3, starts[q] + n - 1)] - z
    upper_quart = z[starts[(np.arange(len(sizes)))] + ((sizes-1)*3//4)][q]
    lower_quart = z[starts + (sizes-1)//4][q]
    median = z[starts + (sizes-1)//2][q]
    iqr = upper_quart - lower_quart
    scale = .035 + iqr / np.sqrt(n)
    # Detect a separation between two non-trivial parts, downweight isolated extremes.
    support = np.minimum(rank + 1, n - rank - 1)
    size_factor = np.sqrt(np.minimum(1., support/4))
    weight = after * size_factor
    best = np.maximum.reduceat(weight, starts)
    split = np.minimum.reduceat(np.where(weight == best[q], rank, n), starts)[q]
    upper = rank > split
    count = np.where(upper, n-1-split, split+1)
    ratio = count/n
    skew = (split+1)/n
    mixed = (best[q] >= .22) & (n >= 8)
    # A two-population interpretation of the pCTR histogram.
    high = ascending >= .16
    mass = np.add.reduceat(high.astype(float), starts)[q]/n
    mixed_p = (mass > 0) & (mass < 1)
    group_rate = np.where(high, mass, 1.-mass)
    centered = (z - median)/(.1 + iqr)
    r = (rank + .5)/n
    right = (rank < n-1)
    left = rank > 0
    gap = (before - after)/scale
    density = np.exp(-.6 * (before + after) / scale) * left * right
    inner = (rank >= 3) & (rank < n-3)
    broad = (before_k - after_k)/(.06 + iqr)
    upper_gap = np.where(right, after/scale, 0.)
    lower_gap = np.where(left, before/scale, 0.)
    vals = dict(high_group=high*1., high_in_mixed=high*mixed_p, minority=mixed_p*(group_rate < .25),
                high_minority=high*(mass < .25), low_minority=(~high)*(mass > .75),
                high_group_centered=high-mass, isolated_high=high*(mass*n < 2), isolated_low=(~high)*((1.-mass)*n < 2),
                high_regime=high*(median >= np.arcsinh(.16/.08)), low_regime=high*(median < np.arcsinh(.16/.08)),
                break_high=upper*mixed, break_size=upper*best[q], break_above=(rank == split+1)*mixed,
                break_below=(rank == split)*mixed, break_minority=(ratio < .25)*mixed,
                break_share=upper*skew*mixed, minor_side=mixed*(ratio < .5),
                gap_above=np.tanh(upper_gap), gap_below=np.tanh(lower_gap),
                gap_asymmetry=np.tanh(gap)*inner, gap_asymmetry3=np.tanh(broad)*inner,
                density=density, density3=np.exp(-(before_k+after_k)/(.1+iqr))*inner,
                surprise=np.tanh(centered), linear=np.clip(centered,-3.,3.),
                large_outlier=1.*(centered > 2), small_outlier=1.*(centered < -2),
                upper_start=(upper_gap >= 1.)*right, lower_start=(lower_gap >= 1.)*left,
                leader=(~right)*1., margin_1=(~right)*np.tanh(lower_gap),
                second=(rank == n-2)*1., first_lone=(~right)*(lower_gap > 1),
                missing=1.*(ascending == 0.), pctr_tail=(ascending >= .35)*1.,
                tiebreak=1.*((left & (before == 0)) | (right & (after == 0))),
                negative_tie=((left & (before == 0)) | (right & (after == 0)))*(ascending>0),
                price_bias=(r-.5)*(a[ix, 23]-.5), fresh_bias=(r-.5)*(a[ix, 28]-.5),
                price_rank=(a[ix, 23]-.5), age_rank=(a[ix,28]-.5))
    inverse = np.empty_like(ix)
    inverse[ix] = np.arange(len(ix))
    return {k: v[inverse].astype(float) for k, v in vals.items()}
