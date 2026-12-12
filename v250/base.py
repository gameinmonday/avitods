"""A common, independently checked baseline at V248 for research only."""
from v233.base import (current, read as v225, paired, cold, ROOT, trial,
                       write, digest, np, pd, PreparedNDCG, verify, dataset)
from v248.stack import archived, shifts, devices, read, changes
from v247.paired import changes as versus
from pathlib import Path
import os,json

ANCHOR = ROOT / 'results_v248/stack'
OUT = ROOT / 'results_v250/baseline'
CACHE = Path(os.environ.get('AVITO_250', '/dev/shm/avito250'))


def raw(b, a, key):
    d = changes(a,read(key))['demand']
    p = shifts(b,a,devices(b))['penalty']
    return archived(b,v225(key),d) + p


def check(b, s, key):
    if key != 'gap':
        verify(b, s, ANCHOR, 'penalty')
        return
    m = PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ref = pd.read_csv(ANCHOR/'gap_query.csv.gz', float_precision='round_trip').set_index('query_index')
    ok = m.ideal>0
    np.testing.assert_allclose(m.per_query(s)[ok],ref.loc[m.group_ids[ok],'penalty'],atol=2.e-15,rtol=0.)


def score(b, gap=False):
    key = 'gap' if gap else str(b.d.name)
    s = CACHE/f'{key}.npy'
    assert digest(s) == json.loads((OUT/'files.json').read_text())[key]['vector']
    x = np.load(s)
    check(b,x,key)
    return x


def report(source, spec, out, names, predict):
    trial(source, spec, out, lambda b, a, z: predict(b, a, score(b), False), names)
    paired(out,names)
    cold(out,lambda b, a, s: predict(b,a,score(b,True),True))
    return versus(out,names,ANCHOR,'penalty','v248')


def prepare():
    CACHE.mkdir(exist_ok=True,mode=0o700,parents=True)
    records = {}
    for key in ['0','1','2','3','4','gap']:
        b,a,z = dataset(4 if key=='gap' else int(key))
        s = raw(b,a,key)
        check(b,s,key)
        path = CACHE/f'{key}.npy'
        np.save(path,s)
        records[key] = dict(rows=len(s),vector=digest(path))
        print(key,records[key],flush=True)
    write(OUT/'files.json',records)


if __name__ == '__main__':
    prepare()
