"""Measure each candidate title match against the competing items in its query."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parent / 'cache'
FEATURES = ['txt_idf_prefix_query_coverage', 'txt_trigram_jaccard',
            'txt_ordered_stem_coverage', 'txt_trigram_title_precision']
names = json.loads((CACHE / 'text_names.json').read_text())
columns = [c + s for c in FEATURES for s in ['_pct', '_gap']]
(CACHE / 'relative_names.json').write_text(json.dumps(columns))
for split in ('train', 'test'):
    group = np.load(CACHE / f'g_{split}.npy', mmap_mode='r')
    text = np.load(CACHE / f'text_{split}.npy', mmap_mode='r')
    out = np.empty((len(group), len(columns)), dtype=np.float32)
    for j,c in enumerate(FEATURES):
        values = pd.Series(text[:, names.index(c)])
        within = values.groupby(group, sort=False)
        out[:, 2*j] = within.rank(method='average', pct=True)
        out[:, 2*j+1] = values - within.transform('max')
    np.save(CACHE / f'relative_{split}.npy', out)
