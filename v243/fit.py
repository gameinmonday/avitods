"""Time splits identical to V216. No validation labels in training or stopping."""
import os
import sys
import time
import json
from pathlib import Path
import numpy as np
import torch
from v216.seed import Blocks, split, ROOT, digest, write
from v243.model import Intent, loss, summarize

CACHE = Path(os.environ.get('AVITO_243', '/dev/shm/avito243'))
OUT = ROOT / 'results_v243/fit'
SPLITS = ['a', 'b', 'h1', 'h2', 'h3']
SEEDS = [243101, 243102, 243103]
EPOCHS = 6


def parts(d, tag):
    if tag in ('a', 'b'):
        code = split(d)
        fold = int(tag == 'b')
        mask = code == 1 - fold
        tests = {0: code == fold}
    else:
        h = int(tag[1:])
        mask = d.day < h
        tests = {i: d.day == i for i in {1: [1, 4], 2: [2], 3: [3, 4], 5: []}[h]}
    assert all(not np.any(mask & m) for m in tests.values())
    return mask, tests


def predict(d, test, net):
    idx = np.flatnonzero(test)
    net.eval()
    preds = np.empty((len(d.group), 5), np.float32)
    routes = []
    with torch.inference_mode():
        for g in d.batches(idx, 3400):
            x, rows = d.batch(g)
            out = net(**x)
            ok = x['ok'].numpy()
            preds[rows[ok]] = summarize(out).numpy()[ok]
            routes.append(out[-1].numpy())
    z = preds[np.repeat(test, d.sizes)]
    assert np.isfinite(z).all()
    return z, np.concatenate(routes).mean(0).tolist()


def train(d, seed, mode, tag):
    cache = CACHE/f'{mode}_{seed}_{tag}'
    meta = OUT/f'{cache.name}.json'
    spec = dict(mode=mode, seed=seed, fold=tag, epochs=EPOCHS,
                source={p: digest(ROOT/p) for p in ['v243/model.py', 'v243/fit.py', 'v216/seed.py',
                                                     'v203/data.py', 'v190/tokens.py']})
    if meta.exists():
        r = json.loads(meta.read_text())
        assert r['params'] == spec
        if all((cache/f).exists() and digest(cache/f) == sha for f, sha in r['files'].items()):
            print('reused', cache.name, flush=True)
            return
    cache.mkdir(exist_ok=True, parents=True, mode=0o700)
    mask, tests = parts(d, tag)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Intent(mode)
    opt = torch.optim.AdamW(net.parameters(), lr=.0019, weight_decay=.035)
    active = np.flatnonzero(mask & d.positive)
    empty = np.flatnonzero(mask & ~d.positive)
    record = dict(params=spec, parameters=sum(p.numel() for p in net.parameters()), train=len(active)+len(empty),
                  eligible=len(active), files={}, routes={}, trace=[])
    print('start', cache.name, record['parameters'], record['train'], flush=True)
    for epoch in range(EPOCHS):
        tic = time.perf_counter()
        net.train()
        train = np.r_[active, rng.choice(empty, size=len(empty)//2, replace=False)]
        batches = d.batches(train, 3584, rng)
        log = []
        for i, g in enumerate(batches):
            x, rows = d.batch(g)
            y = torch.from_numpy(d.y[rows]).float()
            total, values = loss(net(**x), x['x'], y, x['ok'], mode)
            opt.zero_grad(set_to_none=True)
            total.backward()
            step = epoch + i / len(batches)
            opt.param_groups[0]['lr'] = .00025 + .00175 * min(1., .15 + step*3,
                                                               1.-max(0., step-2.)/(EPOCHS-2))
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
            opt.step()
            log.append(values.numpy())
        avg = np.mean(log, axis=0)
        assert np.isfinite(avg).all()
        record['trace'].append(avg.tolist())
        print(cache.name, epoch+1, avg.round(5), round(time.perf_counter()-tic, 2), flush=True)
    if tag == 'h5':
        data = Blocks('test')
        tests = {'test': np.ones(len(data.day), dtype=bool)}
        torch.save(net.state_dict(), cache/'model.pt')
        record['files']['model.pt'] = digest(cache/'model.pt')
    else:
        data = d
    for target, test in tests.items():
        z, routes = predict(data, test, net)
        path = cache/f'{target}.npy'
        np.save(path, z)
        record['files'][path.name] = digest(path)
        record['routes'][str(target)] = routes
    write(meta, record)
    print('finished', cache.name, flush=True)


def load(d, seed, mode, day, h):
    def get(tag):
        folder = CACHE/f'{mode}_{seed}_{tag}'
        r = json.loads((OUT/f'{folder.name}.json').read_text())
        p = folder/f'{day}.npy'
        assert digest(p) == r['files'][p.name]
        return np.load(p)
    if h == 0:
        codes = split(d)
        take = d.day == 0
        fold = np.repeat(codes[take], d.sizes[take])
        result = np.empty((len(fold), 5), np.float32)
        for i, key in enumerate(['a', 'b']):
            result[fold == i] = get(key)
        return result
    return get(f'h{h}')


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = Blocks('train')
    mode = sys.argv[1]
    seeds = [int(x) for x in sys.argv[2].split(',')]
    for seed in seeds:
        for tag in sys.argv[3:] or SPLITS:
            train(d, seed, mode, tag)
