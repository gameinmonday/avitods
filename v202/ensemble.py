"""Average five independent pretraining runs without any seed selection."""
from v190.retrieval import run,CONFIG,DAYS,HEAD,ROOT,sha,TEMP
from v190.diagnose import get
from v190.tilt import NAMES,shifts
from v186.context import current,against,trial,np,pd,write,digest
from v200.evaluate import full
import argparse
OUT=ROOT/'results_v202/ensemble'
SEEDS=[190101,202101,202102,202103,202104]
SPEC=dict(primary='teacher',anchor='V183 expensive',seeds=SEEDS,
    source={f:digest(ROOT/f) for f in ('v190/tokens.py','v190/tilt.py','v190/retrieval.py','v190/diagnose.py')},
    question='V190 teacher was positive on D4 and on both domain-weighted summaries but negative overall. Does averaging five instances improve transfer? Same unrestricted slate reranking, same age splits, all three original hypotheses retained. Mean features before clipping.',
    gate='Unweighted early D1+D2, D3 (three subgroups), D4, late, all, weighted late/all and D0→4 positive over V183. Check direct actions, masked history and stability across seeds. D0 unchanged. Reused dates.')
def mean(day,until=None):
    return np.mean([get(day,until,seed) for seed in SEEDS],axis=0,dtype=np.float64)
def score(b,a,z):
    day=int(b.d.name);base=current(b,a,z)[0]
    if day==0:return {k:base.copy() for k in NAMES}
    return {k:base+d for k,d in shifts(b,a,mean(day)).items()}
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=['fit','score','test'])
    args=cli.parse_args()
    if args.stage in ['fit','test']:
        for seed in SEEDS:
            for n in ([1,2,3] if args.stage=='fit' else [5]):
                try:
                    for day in DAYS[n]:get(day,n,seed)
                except FileNotFoundError:run(n,seed)
    else:
        trial('v202/ensemble.py',SPEC,OUT,score,NAMES)
        against(OUT,NAMES)
        full(OUT,lambda b,a,base:{k:base+d for k,d in shifts(b,a,mean(4,1)).items()})
