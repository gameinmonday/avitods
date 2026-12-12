"""Matched V260 controls on the same initial parameters."""
from v260.fit import ROOT,Blocks,SEEDS,load,digest
from v250.base import report
from v233.base import np,pd,middle,zscore,PreparedNDCG

OUT=ROOT/'results_v262/controls'
MODES=['detached','joint','partial','plain','full']
NAMES=MODES+['with_'+k for k in MODES]
SPEC=dict(anchor='V248 penalty',primary='detached',seed=SEEDS[0],
    source={p:digest(ROOT/p) for p in ['v260/fit.py','v260/model.py','v250/base.py']},
    rule='First V260 training seed. Compare a detached content vector, joint updates, '
         '5 percent backpropagation through the content representation, disabling content features '
         'and disabling the censoring of recent views. In partial mode the explicit attention similarity '
         'uses detached word vectors. All modes preserve direct updates of category and location embeddings.',
    gate='Ablation only. Results of the first seed do not establish superiority of a training strategy.')


if __name__=='__main__':
    d=Blocks('train')
    def predict(b,a,s,gap):
        day=int(b.d.name)
        h=1 if gap else min(day,3)
        v={k:load(d,k,SEEDS[0],day,h)[:,0].astype(float) for k in MODES}
        return {**v,**{'with_'+k:middle(b,s,.04*zscore(b,t)) for k,t in v.items()}}
    report('v262/controls.py',SPEC,OUT,NAMES,predict)
