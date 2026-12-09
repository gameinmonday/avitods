"""Measure single-search latency and the end-to-end CSV CLI on one CPU thread.

Run from the solution root:
    python v6/benchmark.py --model v6/tiny/tiny.pt --data data/test.csv.gz
No relevance labels or training steps are used.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

# Set thread counts before numerical libraries are imported, including in the CLI subprocess.
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KEYS = ["search_id", "item_id"]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def cpu_details():
    model = platform.processor() or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    quota = Path("/sys/fs/cgroup/cpu.max")
    return {
        "model": model,
        "architecture": platform.machine(),
        "logical_cpus_available_to_process": len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count(),
        "cgroup_cpu_max": quota.read_text().strip() if quota.is_file() else None,
        "torch_intraop_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def raw_queries(path, n_warmup, n_sample, seed):
    """Choose distinct queries uniformly with a fixed seed; materialize their raw rows."""
    boundaries = []
    n_rows = 0
    last_id = None
    dtypes = {name: "string" for name in (*KEYS, "query", "title")}
    for chunk in pd.read_csv(path,usecols=["search_id"],dtype={"search_id":str},
                             keep_default_na=False,chunksize=80_000):
        ids = chunk.search_id.to_numpy()
        if not len(ids):
            continue
        changed = np.r_[ids[0] != last_id, ids[1:] != ids[:-1]]
        boundaries.extend(ids[changed].tolist())
        n_rows += len(ids)
        last_id = ids[-1]
    if len(set(boundaries)) != len(boundaries):
        raise ValueError("CSV rows must be contiguous by search_id.")
    if len(boundaries) < n_warmup + n_sample:
        raise ValueError("Reduce --warmup or --queries for this input.")
    selected = np.random.default_rng(seed).choice(len(boundaries),n_warmup+n_sample,replace=False)
    ordered_ids = [boundaries[i] for i in selected]
    chosen = set(ordered_ids)
    segments = {}
    for chunk in pd.read_csv(path, dtype=dtypes, keep_default_na=False,
                                 usecols=lambda col: col != "target", chunksize=80_000):
        part = chunk.loc[chunk.search_id.isin(chosen)]
        for key, group in part.groupby("search_id",sort=False):
            segments.setdefault(key,[]).append(group.copy())
    if set(segments) != chosen:
        raise RuntimeError("The sampled queries changed between CSV reads.")
    frames = [pd.concat(segments[key],ignore_index=True) for key in ordered_ids]
    return frames[:n_warmup],frames[n_warmup:],n_rows,len(boundaries)


def summary_ms(ns):
    ms = np.asarray(ns,dtype=np.float64) / 1e6
    return {"median_ms":float(np.median(ms)), "p95_ms":float(np.percentile(ms,95)),
            "mean_ms":float(np.mean(ms))}


def score_one(tiny, model, spec, raw):
    before = time.perf_counter_ns()
    features = tiny.prepare_frame(raw)
    encoded = time.perf_counter_ns()
    probabilities = np.asarray(tiny.predict_proba(model,spec,features))
    scores = tiny.expected_gain(probabilities)
    finished = time.perf_counter_ns()
    if scores.shape != (len(raw),) or not np.isfinite(scores).all():
        raise ValueError("Invalid single-query scores.")
    return scores, encoded-before, finished-encoded, finished-before


def verify_csv(path, expected, n_rows):
    """Compare every measured single-search response with the actual CLI output."""
    ids = set(expected)
    total = 0
    sample = []
    for frame in pd.read_csv(path,dtype={k:str for k in KEYS},chunksize=80_000):
        if list(frame.columns) != ["search_id","item_id","score"]:
            raise ValueError("Unexpected CLI output columns.")
        if not np.isfinite(frame.score.to_numpy()).all():
            raise ValueError("Nonfinite CLI scores.")
        total += len(frame)
        sample.append(frame.loc[frame.search_id.isin(ids)])
    a = pd.concat(sample,ignore_index=True).set_index(KEYS)
    b = pd.concat(expected.values(),ignore_index=True).set_index(KEYS)
    aligned = a.join(b,how="outer",validate="one_to_one",lsuffix="_cli",rsuffix="_single")
    if total != n_rows or len(a) != len(b) or aligned.isna().any().any():
        raise ValueError("Batch and single-query keys differ.")
    diff = np.abs(aligned.score_cli-aligned.score_single)
    max_error = float(diff.max())
    # Batched CPU matrix operations may round the last few float32 digits differently.
    if not np.allclose(aligned.score_cli,aligned.score_single,rtol=2e-5,atol=2e-6):
        raise ValueError(f"Single-search and CSV predictions differ: maximum error {max_error:.7g}")
    return {"rows_with_finite_cli_scores":total, "sampled_scores_compared":len(diff),
            "max_absolute_score_error":max_error}


def run(args):
    sys.path.insert(0, str(HERE))
    import tiny
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads()!=1:
            raise

    data = args.data.resolve()
    checkpoint = args.model.resolve()
    warmup,sampled,n_rows,n_groups = raw_queries(data,args.warmup,args.queries,args.seed)
    start = time.perf_counter_ns()
    model,spec = tiny.load_checkpoint(checkpoint)
    load_ms = (time.perf_counter_ns()-start)/1e6
    model.eval()
    if any(p.device.type!="cpu" for p in model.parameters()):
        raise RuntimeError("Expected a CPU checkpoint.")
    t_encode,t_infer,t_total = [],[],[]
    sampled_scores = {}
    sizes = [len(raw) for raw in sampled]
    with torch.inference_mode():
        for raw in warmup:
            score_one(tiny,model,spec,raw)
        for raw in sampled:
            scores,enc,predict,total = score_one(tiny,model,spec,raw)
            t_encode.append(enc)
            t_infer.append(predict)
            t_total.append(total)
            prediction = raw[KEYS].copy()
            prediction["score"] = scores
            sampled_scores[str(raw.search_id.iloc[0])] = prediction

    durations = []
    with tempfile.TemporaryDirectory(prefix="ranking-inference-benchmark-") as directory:
        output = Path(directory)/"scores.csv"
        for repeat in range(args.batch_repeats):
            output.unlink(missing_ok=True)
            command = [sys.executable,str(HERE/"tiny.py"),"predict","--model",str(checkpoint),
                       "--data",str(data),"--output",str(output),"--threads","1"]
            begin = time.perf_counter()
            result = subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            elapsed = time.perf_counter()-begin
            if result.returncode:
                raise RuntimeError("Prediction CLI failed.\n"+result.stdout[-3000:])
            durations.append(elapsed)
            print(f"CSV pass {repeat+1}: {elapsed:.3f}s for {n_rows} rows", flush=True)
        checks = verify_csv(output,sampled_scores,n_rows)
    batch_median = float(np.median(durations))
    n_parameters = sum(p.numel() for p in model.parameters())
    tensor_bytes = sum(p.nelement()*p.element_size() for p in model.state_dict().values())
    share = {
        "measured_at_utc":datetime.now(timezone.utc).isoformat(),
        "cpu":cpu_details(),
        "data":{"filename":data.name,"bytes":data.stat().st_size,"rows":n_rows,"searches":n_groups},
        "model":{"filename":checkpoint.name,"checkpoint_bytes":checkpoint.stat().st_size,
                 "checkpoint_sha256":sha256(checkpoint),"parameters":n_parameters,
                 "state_tensor_bytes":tensor_bytes,
                 "checkpoint_load_ms_after_python_imports":load_ms},
        "single_search":{
            "scope":"One complete raw search as an in-memory pandas DataFrame, through feature preparation, probability prediction and scoring. CSV parsing, network, model loading and request parsing are outside this interval.",
            "sample_method":"Uniform random sample of distinct complete queries without replacement; warmup uses separate queries.",
            "seed":args.seed,"warmup_searches":len(warmup),"measured_searches":len(sampled),
            "measured_candidates":sum(sizes),"candidate_count_median":float(np.median(sizes)),
            "candidate_count_p95":float(np.percentile(sizes,95)),
            "end_to_end":summary_ms(t_total),"feature_preparation":summary_ms(t_encode),
            "prediction_api_and_score_after_preparation":summary_ms(t_infer),
        },
        "csv_batch":{
            "scope":"New Python CLI subprocess for each pass; model load, input CSV read/decompression, encoding, neural inference and writing the complete score CSV included. Input file was already read for sampling, so OS file cache may be warm. Validation below is timed separately.",
            "full_pass_seconds":durations,"median_seconds":batch_median,
            "rows_per_second_at_median":n_rows/batch_median,
            "searches_per_second_at_median":n_groups/batch_median},
        "verification":checks,
        "reproduce":f"python v6/benchmark.py --model PATH_TO_{checkpoint.name} --data PATH_TO_{data.name} --queries {args.queries} --warmup {args.warmup} --batch-repeats {args.batch_repeats} --seed {args.seed}",
    }
    args.output.parent.mkdir(exist_ok=True,parents=True)
    tmp=args.output.with_suffix(".partial.json")
    tmp.write_text(json.dumps(share,indent=2,ensure_ascii=False)+"\n")
    tmp.replace(args.output)
    print(json.dumps(share,ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=HERE/"benchmark.json")
    parser.add_argument("--queries",type=int,default=512)
    parser.add_argument("--warmup",type=int,default=64)
    parser.add_argument("--batch-repeats",type=int,default=3)
    parser.add_argument("--seed",type=int,default=4809)
    options=parser.parse_args()
    if min(options.queries,options.batch_repeats)<1 or options.warmup<0:
        parser.error("Use positive query/repeat counts and nonnegative warmup.")
    run(options)
