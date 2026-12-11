"""One fixed pairwise transfer from previously co-displayed exact listing IDs."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta
from v9.history_shift import keys
from v15.metric_boundary import Boundary

OUT = ROOT / "results_v19/graph"
DESIGN = {
    "version": 1,
    "method": "Sparse overlap on exact item IDs, matching an entire historical and current search if at least two listings coincide. Both endpoints of each pair must occur in both searches.",
    "history": "Past pCTR only, no action/target or historical fitted predictions. Day 0 has empty history; D1 uses D0, D2 uses D0-1; D3 and D4 use D0-2. Competition test uses D0-4, excluding all test history.",
    "evidence": "For every pair of common listings in each matched slate pair, pCTR ties abstain. r_ij=sign(pctr_past_i-pctr_past_j)-tanh((v15_i-v15_j)/0.5).",
    "weight": "w_ij=min(1,(overlap-1)/4)*exp(-abs(v15_i-v15_j)/0.7).",
    "score": "v15_i + 0.10 * sum_j(w_ij*r_ij)/(1+sum_j(w_ij)); each previous slate contributes its own votes.",
    "gate": "Positive early pooled (D0-2) and at least one of D1,D2 improved vs V15. D3 delta positive with >=3 of 5 positive folds; D4, pooled all, and V11 primary-weighted D3-4 positive. Candidate fixed before any NDCG calculation; historical failures still evaluate diagnostically, without retuning."
}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    filename = OUT / "choice.json"
    if filename.is_file() and json.loads(filename.read_text()) != DESIGN:
        raise ValueError("An incompatible design has already been frozen")
    if not filename.is_file():
        write(filename, DESIGN)
    return digest(filename)


def load(name):
    return np.load(ROOT / "cache" / (name+".npy"), mmap_mode="r", allow_pickle=False)


def graph_inputs(part):
    columns = json.loads((ROOT / "cache/names.json").read_text())
    return {"group": load(f"g_{part}"), "day": load(f"day_{part}"), "item": keys(part),
            "pctr": np.ascontiguousarray(load(f"X_{part}")[:, columns.index("pctr")], dtype=float)}


def subset(data, idx):
    return {key: values[idx] for key, values in data.items()}


def incidence(groups, codes, vocabulary):
    starts = group_starts(groups)
    stops = np.r_[starts[1:], len(groups)]
    matrix = csr_matrix((np.ones(len(groups), dtype=np.float32), codes, np.r_[starts,len(groups)]),
                        shape=(len(starts),vocabulary))
    matrix.sort_indices()
    return starts, stops, matrix


def adjusted(history, today, anchor):
    hi, current = history['item'], today['item']
    count = len(current)
    group = today['group']
    if len(hi) == 0:
        return anchor.copy(), {"searches": len(group_starts(group)), "matched_query_pairs": 0,
                               "searches_with_overlap2": 0, "searches_with_overlap3": 0,
                               "rows_with_comparative_votes": 0, "fraction_rows_with_votes": 0., "rms_score_delta": 0.}
    # Compact factorization depends only on the IDs; no target or exposure statistic
    # is inferred through the joint addressing of the two incidence matrices.
    em, unique = pd.factorize(np.r_[hi, current], sort=False)
    hi, current = np.split(em.astype(np.int32), [len(hi)])
    hs, he, prior = incidence(history['group'], hi.copy(), len(unique))
    cs, ce, dest = incidence(group, current.copy(), len(unique))
    matches = (dest @ prior.T).tocsr()
    matches.data[matches.data < 2] = 0
    matches.eliminate_zeros()
    num = np.zeros(count); den = np.zeros(count)
    matched3 = 0
    for q in np.flatnonzero(np.diff(matches.indptr)):
        a, b = cs[q], ce[q]
        off, end = matches.indptr[q:q+2]
        matched3 += int(matches.data[off:end].max() >= 3)
        for h, overlap in zip(matches.indices[off:end], matches.data[off:end]):
            first, last = hs[h], he[h]
            _, before, now = np.intersect1d(hi[first:last], current[a:b], assume_unique=True, return_indices=True)
            if len(now) != int(overlap):
                raise ValueError("Co-occurrence count mismatch")
            rows = a + now
            old = history['pctr'][first + before]
            past_sign = np.sign(old[:,None] - old)
            dif = anchor[rows,None] - anchor[rows]
            proximity = np.exp(-np.abs(dif)/.7)
            weight = np.minimum(1., (overlap-1.)/4.) * proximity
            weight[past_sign==0] = 0.
            num[rows] += (weight * (past_sign - np.tanh(dif/.5))).sum(axis=1)
            den[rows] += weight.sum(axis=1)
    correction = .10 * num / (1. + den)
    if not np.isfinite(correction).all() or np.max(np.abs(correction)) > .2:
        raise ValueError("Invalid graph adjustment")
    return anchor + correction, {"searches": len(cs), "matched_query_pairs": int(matches.nnz),
                                  "searches_with_overlap2": int((np.diff(matches.indptr)>0).sum()),
                                  "searches_with_overlap3": matched3,
                                  "rows_with_comparative_votes": int((den>0).sum()),
                                  "fraction_rows_with_votes": float((den>0).mean()),
                                  "rms_score_delta": float(np.sqrt(np.mean(correction*correction)))}


def summary(frame):
    return {"n": len(frame), **{k: float(frame[k].mean()) for k in ('v15','fixed01','candidate')},
            **{f'vs_{k}': paired_delta(frame.candidate,frame[k]) for k in ('v15','fixed01')},
            "improved": int((frame.candidate>frame.v15).sum()), "harmed":int((frame.candidate<frame.v15).sum())}


def evaluate_day(day, data, reference):
    bench = Boundary(day, labels=True)
    d = bench.d
    v15, _ = bench.predict(.25)
    rows = np.flatnonzero(data['day'] == day)
    np.testing.assert_array_equal(rows, d.rows)
    past = subset(data, data['day'] < min(day,3))
    today = subset(data, rows)
    np.testing.assert_array_equal(today['group'],d.group)
    score, diag = adjusted(past, today, v15)
    m = PreparedNDCG(d.group,d.item,d.y); keep = m.ideal>0
    vals = lambda s: m.per_query(s)[keep]
    query = m.group_ids[keep]
    frame = pd.DataFrame(dict(day=day,query_index=query,fold=d.fold[m.starts][keep],candidate=vals(score),
                              v15=vals(v15),fixed01=vals(bench.blend99)))
    basis = reference.loc[query]
    np.testing.assert_array_equal(basis.day, np.full(len(frame),day))
    for key,c in [('v15','candidate'),('fixed01','blend99')]:
        np.testing.assert_allclose(frame[key],basis[c],atol=2e-15,rtol=0.)
    print(day,diag,summary(frame)['vs_v15'],flush=True)
    return frame,diag


def weighted(frame, clip):
    w = np.clip(frame.pooled_odds.to_numpy(),*clip)
    delta=(frame.candidate - frame.v15).to_numpy()
    avg = float(np.average(delta,weights=w)); n = len(frame)
    se = float(np.sqrt(n/(n-1)*np.sum((w*(delta-avg))**2))/w.sum())
    return {'eligible':n, 'ess':float(w.sum()**2/np.dot(w,w)),
            'v15':float(np.average(frame.v15,weights=w)),'candidate':float(np.average(frame.candidate,weights=w)),
            'fixed01':float(np.average(frame.fixed01,weights=w)), 'delta_vs_v15':avg,'ci95':[avg-1.96*se,avg+1.96*se]}


def backtest():
    frozen = freeze()
    data = graph_inputs('train')
    basis = pd.read_csv(ROOT/'results_v15/metric/per_query.csv.gz',float_precision='round_trip').set_index('query_index',verify_integrity=True)
    pieces=[]; cover={}; days={}
    for day in range(5):
        if day==3:
            early = summary(pd.concat(pieces,ignore_index=True))
            write(OUT/'early.json',dict(design_sha256=frozen,early=early,passed=bool(early['vs_v15']['mean']>0 and any(days[str(i)]['vs_v15']['mean']>0 for i in [1,2]))))
        if day>=3 and digest(OUT/'choice.json') != frozen:
            raise ValueError('Recipe changed after early phase')
        frame,cover[str(day)] = evaluate_day(day,data,basis)
        pieces.append(frame); days[str(day)] = summary(frame); gc.collect()
    q = pd.concat(pieces,ignore_index=True)
    ids = pd.read_csv(ROOT/'results_all_days/per_query.csv.gz',usecols=['day','query_index','search_id'],dtype={'search_id':str})
    q = q.merge(ids,on=['day','query_index'],validate='one_to_one')
    if len(q)!=len(basis): raise ValueError('Lost original active queries')
    odds = pd.read_csv(ROOT/'results_v11/shift/oof_query_odds.csv.gz',usecols=['day','search_id','pooled_odds'],dtype={'search_id':str})
    q=q.merge(odds,on=['day','search_id'],validate='one_to_one')
    if len(q)!=len(basis) or not np.isfinite(q.pooled_odds).all(): raise ValueError('Lost V11 odds')
    policy=json.loads((ROOT/'results_v11/shift/report.json').read_text())['method']['clips']
    shift={key: {k: weighted(part,v) for k,v in policy.items()}
           for key,part in [('all',q),('days3_4',q[q.day>=3])]}
    all_scores=summary(q); folds={str(i):summary(z) for i,z in q[q.day==3].groupby('fold')}
    early=json.loads((OUT/'early.json').read_text());wins=sum(x['vs_v15']['mean']>0 for x in folds.values())
    passed = early['passed'] and wins>=3 and all(days[str(i)]['vs_v15']['mean']>0 for i in (3,4)) and all_scores['vs_v15']['mean']>0 and shift['days3_4']['primary']['delta_vs_v15']>0
    q.to_csv(OUT/'per_query.csv.gz',index=False,float_format='%.17g')
    write(OUT/'report.json',dict(recipe_sha256=frozen,early_sha256=digest(OUT/'early.json'),coverage=cover,
              days=days,all=all_scores,days3_4=summary(q[q.day>=3]),folds_day3=folds,day3_wins=wins,
              shift_v11=shift,eligible_for_export=bool(passed)))


def export():
    report=json.loads((OUT/'report.json').read_text())
    if not report['eligible_for_export'] or digest(OUT/'choice.json')!=report['recipe_sha256']:
        raise ValueError('This fixed candidate did not meet its export criterion')
    bench=Boundary('test',labels=False);v15,_=bench.predict(.25)
    train, test=graph_inputs('train'),graph_inputs('test')
    if train['day'].max() >= test['day'].min(): raise ValueError('Expected past-to-future test split')
    s,diag=adjusted(train,test,v15)
    np.save(OUT/'scores_test.npy',s);write(OUT/'test_coverage.json',diag)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=['backtest','export'])
    {'backtest':backtest,'export':export}[cli.parse_args().stage]()
