"""Copy only audited, independently trained five-day checkpoints to the release."""
from v216.seed import CACHE,SEEDS,OUT as INFO,digest,ROOT,json
from v222.decision import SEEDS as RELEASE
import shutil
def freeze():
    assert SEEDS==RELEASE
    out=ROOT/'results_v222/weights'
    out.mkdir(exist_ok=True,parents=True)
    for seed in SEEDS:
        path=CACHE/f'{seed}_5.pt'
        target=out/f'{seed}.pt'
        meta=json.loads((INFO/f'{seed}_5.json').read_text())
        assert digest(path)==meta['weights']
        assert meta['training']['params']['until']==5
        shutil.copyfile(path,target)
        assert digest(target)==meta['weights']
if __name__=='__main__':freeze()
