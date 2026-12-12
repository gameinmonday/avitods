"""Rebuild V225 and its subsequent ranking steps from the official three CSVs."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import tempfile
from v45.reproduce import sha, stage_sources, link, NAMES

ROOT = Path(__file__).resolve().parents[1]
STAGES = {240: ('demand', 225), 248: ('penalty', 240), 258: ('review', 248), 263: ('allow', 258), 267: ('open', 258)}
FILES = {'scores.npy': 'score_vector_sha256', 'submission.csv': 'csv_sha256',
         'submission.csv.gz': 'csv_gz_sha256', 'submission-top10.txt': 'packed_sha256'}


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--version', type=int, required=True, choices=list(STAGES))
    ap.add_argument('--data-dir', default=ROOT/'data', type=Path)
    ap.add_argument('--work-dir', required=True, type=Path)
    ap.add_argument('--navec', type=Path)
    prior = ap.add_mutually_exclusive_group()
    prior.add_argument('--reuse-components', type=Path, help='Validated input directory of the V225 build.')
    prior.add_argument('--reuse-v225', type=Path, help='Use a previously reproduced V225 directory and skip base training.')
    ap.add_argument('--audit-tiny', action='store_true')
    ap.add_argument('--plan', action='store_true')
    args = ap.parse_args()
    dst = args.work_dir.resolve()
    data = args.data_dir.resolve()
    path = []
    v = args.version
    while v != 225:
        if v in path:
            raise RuntimeError('Loop in ranking stages')
        path.insert(0, v)
        v = STAGES[v][1]
    command = [sys.executable, '-u', '-m', 'v45.reproduce', '--version', '225', '--data-dir', str(data),
               '--work-dir', str(dst)]
    if args.reuse_components:
        command += ['--reuse-components', str(args.reuse_components.resolve())]
    if args.navec:
        command += ['--navec', str(args.navec.resolve())]
    if args.audit_tiny:
        if args.reuse_components or args.reuse_v225:
            ap.error('Use --audit-tiny with the fresh build')
        command.append('--audit-tiny')
    expected = {}
    for number in path:
        name = STAGES[number][0]
        ref = ROOT / f'v{number}/reference/decision'
        choice = json.loads((ref/'choice.json').read_text())
        for src, file_hash in choice['source'].items():
            if sha(ROOT/src) != file_hash:
                raise RuntimeError(f'Unexpected file {src}')
        if number in (263,267):
            prefix = 'augment' if number == 263 else 'detached'
            for seed,checksum in choice['weights'].items():
                if sha(ROOT/f'v{number}/reference/weights/{prefix}_{seed}_h5.pt') != checksum:
                    raise RuntimeError(f'Unexpected model weights for {seed}')
        expected[number] = json.loads((ref/name/'export.json').read_text())
    print('V225 followed by', path, flush=True)
    if args.plan:
        if not args.reuse_v225:
            subprocess.run(command+['--plan'], cwd=ROOT, check=True)
        return
    if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
        ap.error('Use a new or empty build directory')
    if args.reuse_v225:
        dst.mkdir(exist_ok=True, parents=True)
        stage_sources(ROOT, dst)
        for file in NAMES:
            source = data/file
            link(source if source.exists() else ROOT/'data'/file, dst/'data'/file)
        for file in ('cache/g_test.npy', 'cache/X_test.npy', 'cache/item_test.npy', 'cache/day_test.npy',
                     'results_v225/decision/memory/scores.npy'):
            link(args.reuse_v225/file, dst/file)
        if 258 in path:
            link(args.reuse_v225/'v6/tiny/probs_test.npy',dst/'v6/tiny/probs_test.npy')
        if 263 in path or 267 in path:
            for file in ('cache/text_test.npy','v2/cache/offer_shape_test.npy'):
                link(args.reuse_v225/file,dst/file)
    else:
        subprocess.run(command, cwd=ROOT, check=True)
    if 263 in path or 267 in path:
        # The shared chronological utilities read the original history masking plan on import.
        plan = dst/'v183/reference/stress/recipe.json'
        if sha(plan) != '091ba15cbe0cd78ddd150f7dd842500bf39faf19761b36bb1b17c02adf13f39d':
            raise RuntimeError('Unexpected masking plan')
        copy = dst/'results_v183/stress/recipe.json'
        if not copy.exists():
            link(plan,copy)
        assert sha(copy)==sha(plan)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(dst)
    env['AVITO_252'] = str(dst/'results_v252/inputs')
    env['AVITO_253'] = str(dst/'results_v253/inputs')
    env['AVITO_TEXT_CACHE'] = str(dst/'results_v222/tokens')
    env.update({k:'1' for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
    results = {}
    for v in path:
        subprocess.run([sys.executable, '-u', '-m', f'v{v}.export'], cwd=dst, check=True, env=env)
        folder = dst / f'results_v{v}/decision' / STAGES[v][0]
        result = {name: sha(folder/name) for name in FILES}
        for filename, field in FILES.items():
            if result[filename] != expected[v][field]:
                raise RuntimeError(f'V{v} differs at {filename}')
        results[str(v)] = result
    print(json.dumps(dict(output=str(folder), verified=results), indent=2))


if __name__ == '__main__':
    run()
