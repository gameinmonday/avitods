"""Taste changes on exactly matched sets of earlier ads. No target is used here."""
from pathlib import Path
import numpy as np
import os
import json
from v233.base import ROOT, write, digest, dataset
from v216.seed import Blocks, split

OUT = ROOT / 'results_v249/shared'
CACHE = Path(os.environ.get('AVITO_249', '/dev/shm/avito249'))
NAMES = ['same', 'support', 'unique', 'agreement', 'prior', 'fresh', 'promotion', 'demotion',
         'change', 'effective', 'same_geo', 'same_query', 'old_vs_new', 'local_change', 'remote_change',
         'confidence', 'new_cheaper', 'new_expensive', 'peer_price', 'upper', 'slate_overlap']


def centered_rank(v, groups, sizes):
    order = np.lexsort((v, groups))
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    left = np.r_[True, (groups[order][1:] != groups[order][:-1]) | (v[order][1:] != v[order][:-1])]
    j = np.flatnonzero(left)
    mid = .5 * (j + np.r_[j[1:], len(order)] - 1.)
    r = mid[np.cumsum(left)[inv]-1] - (np.cumsum(sizes)-sizes)[groups]
    return (r*2 - sizes[groups] + 1.) / np.maximum(1, sizes[groups]-1.)


def joined(u, v):
    order = np.argsort(u, kind='stable')
    lo = np.searchsorted(u[order], v)
    hi = np.searchsorted(u[order], v, side='right')
    number = hi-lo
    i = np.repeat(np.arange(len(v)), number)
    j = order[np.arange(len(i)) + np.repeat(lo - (np.cumsum(number)-number), number)]
    assert np.array_equal(u[j], v[i])
    return i,j


def comparisons(ids, g, price, pctr, location, query, other_ids, a, other_g, other_query):
    """Match earlier offers with the same item and price, then form historical slate pairs."""
    i,j = joined(ids, other_ids)
    same = (price[j] > 0) & (price[j] == a[i,1]) & (pctr[j] > 0) & (a[i,0] > 0)
    i,j = i[same], j[same]
    segments = (other_g[i].astype(np.int64)<<32) | g[j].astype(np.int64)
    sort = np.argsort(segments, kind='stable')
    i,j = i[sort],j[sort]
    grp = segments[sort]
    offsets = np.r_[0, np.where(np.diff(grp)!=0)[0]+1]
    count = np.diff(np.r_[offsets, len(i)])
    select = np.repeat(count>=2, count)
    i,j = i[select], j[select]
    count = count[count>=2]
    result = np.zeros((len(a),len(NAMES)),dtype=np.float32)
    if not len(count):
        return result
    groups = np.repeat(np.arange(len(count)), count)
    offsets = np.cumsum(count)-count
    def avg(x):
        return (np.add.reduceat(x,offsets)/count)[groups]
    def logit(x):
        return np.log(x.astype(float)/np.maximum(.001, 1.-x.astype(float)))
    prev = logit(pctr[j])
    now = logit(a[i,0])
    before = centered_rank(prev, groups, count)
    currently = centered_rank(now, groups, count)
    p = prev-avg(prev)
    q = now-avg(now)
    reg = (avg(p*q)/(.025+avg(p*p))).clip(0,1.8)
    innovation = (q-reg*p).clip(-1.5, 1.5)
    geo = (location[j] == a[i,4])*1.
    phrase = (query[j] == other_query[i])*1.
    normalized = (currently-before)*.5
    support = count[groups]-1.
    certainty = support/(support+3.)
    values = np.log(price[j].astype(float))
    price_gap = (values-avg(values)).clip(-2.,2.)
    effect = np.sign(currently)*np.sign(before)
    def total(x):
        return np.bincount(i, weights=x, minlength=len(a))
    mass = total(certainty)
    n = np.bincount(i, minlength=len(a))
    aggregate = lambda x: total(x*certainty)/np.maximum(mass, .01)
    peak = np.zeros(len(a))
    np.maximum.at(peak, i, support)
    prior = aggregate(before)
    changed = aggregate(innovation)
    now_rank = aggregate(currently)
    count_by_slate = np.bincount(other_g)
    frac = np.bincount(other_g, weights=(n>0))[other_g]/np.maximum(count_by_slate[other_g], 1)
    data = [(n>0), peak, n, aggregate(effect), prior, now_rank, aggregate(normalized>0),
            aggregate(normalized<0), changed, aggregate(normalized), aggregate(geo),
            aggregate(phrase), aggregate(q-p), aggregate(geo*innovation), aggregate((1.-geo)*innovation),
            mass/(mass+1.), aggregate((normalized>0)*(price_gap<0)), aggregate((normalized>0)*(price_gap>0)),
            aggregate(price_gap), aggregate((currently>0)&(before>0)), frac]
    for k,x in enumerate(data):
        result[:,k] = x
    assert np.isfinite(result).all()
    return result


def build():
    CACHE.mkdir(exist_ok=True,mode=0o700,parents=True)
    data = Blocks('train')
    folds = split(data)
    hist = np.load(ROOT/'cache/X_train.npy',mmap_mode='r')
    item = np.load(ROOT/'v3/empirical/keys/items_train.npy', mmap_mode='r')
    phrase = np.load(ROOT/'nn_cache/train_query.npy',mmap_mode='r')
    assert len(phrase)==len(item) and item.ndim == phrase.ndim == 1
    for tag in ['0','1','2','3','4','gap']:
        day = 4 if tag=='gap' else int(tag)
        b,a,z = dataset(day)
        out = np.zeros((len(a),len(NAMES)), dtype=np.float32)
        h = 1 if tag=='gap' else min(day,3)
        for part in ([0,1] if day==0 else [None]):
            learn = np.repeat(folds == 1-part if day == 0 else data.day < h, data.sizes)
            test = folds[b.d.group] == part if day==0 else np.ones(len(a),bool)
            ix = b.d.rows[test]
            assert not learn[ix].any()
            out[test] = comparisons(item[learn], data.group[learn], hist[learn,1], hist[learn,0],
                                    hist[learn,4], phrase[learn], item[ix], a[test], b.d.group[test], phrase[ix])
        file = CACHE/f'{tag}.npy'
        np.save(file, out)
        coverage = dict(affected_rows=int(out[:,0].sum()), rows=len(a),
                        queries=int(np.maximum.reduceat(out[:,0], b.starts).sum()), total=len(b.starts))
        write(OUT/f'{tag}.json', dict(coverage=coverage, sha256=digest(file), source=digest(Path(__file__))))
        print('coverage', tag, coverage, flush=True)


def read(tag):
    file = CACHE/f'{tag}.npy'
    receipt = json.loads((OUT/f'{tag}.json').read_text())
    assert digest(file) == receipt['sha256']
    assert digest(Path(__file__)) == receipt['source']
    return np.load(file, mmap_mode='r')


if __name__ == '__main__':
    build()
