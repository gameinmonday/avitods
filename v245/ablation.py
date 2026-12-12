"""Matched training sets and seed for each V243 auxiliary modelling choice."""
from v233.base import (current, paired, cold, zscore, middle, ROOT, trial, digest, np,
                       pd, PreparedNDCG, dataset)
from v243.fit import SEEDS, Blocks, load

OUT = ROOT / 'results_v245/ablation'
MODES = ['joint', 'single', 'no_teacher', 'stop']
NAMES = [*MODES, *['with_'+k for k in MODES]]
SPEC = dict(primary='joint', anchor='V225 memory', seed=SEEDS[0],
            source={p: digest(ROOT/p) for p in ['v243/model.py', 'v243/fit.py', 'v233/base.py']},
            rule='Compare four individual fits sharing the first seed, folds, number of epochs and training '
                 'samples. Controls use only the first latent intention, remove the auxiliary teacher and '
                 'its residuals, or stop gradients from the action labels through the content path. '
                 'Then try each as a 0.04 correction to V225 at places 4 through 10.',
            gate='Mechanism study, not used to select V244. All dates in prior use.')


def predict(d, b, s, gap=False):
    day = int(b.d.name)
    h = 1 if gap else min(day, 3)
    y = {mode: load(d, SEEDS[0], mode, day, h)[:, 0].astype(float) for mode in MODES}
    return {**y, **{'with_'+k: middle(b, s, .04*zscore(b, a)) for k, a in y.items()}}


if __name__ == '__main__':
    d = Blocks('train')
    trial('v245/ablation.py', SPEC, OUT, lambda b, a, z: predict(d, b, current(b, a, z)), NAMES)
    paired(OUT, NAMES)
    cold(OUT, lambda b, a, s: predict(d, b, s, True))
