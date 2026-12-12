"""XGBoost, CatBoost, LightGBM, attention and their blends on matched dates."""
from v264.train import load,ALGS,SEEDS,ROOT,Blocks,digest,np,PreparedNDCG
from v250.base import report
from v233.base import zscore,pd
from v222.guard import vote
from v254.stability import load as attention,SEEDS as A_SEEDS

OUT=ROOT/'results_v265/families'
NAMES=['xgb','cat','lgb','trees','network','equal','weighted','median',
       'xg_vote','cat_vote','lgb_vote','tree_vote','net_vote','equal_vote','quorum','common']
SPEC=dict(anchor='V248 penalty',primary='equal_vote',seeds=SEEDS,attention=A_SEEDS,
    source={p:digest(ROOT/p) for p in ['v264/train.py','v253/fit.py','v252/warp.py','v222/guard.py','v250/base.py']},
    rule='Three boosted tree implementations each train three seeds with the same two pCTR scales '
         'and the V216 query splits. Average the within-query standardized logits, then give equal '
         'weight to the aggregate trees and the V253 attention models. Controls include standalone '
         'methods, equal weight per family, median of families, majority and strict agreement of '
         'adjacent improvements at places 4 through 10, using the same .04 strength as V254.',
    gate='No weight search. Compare standalone and incremental scores. For incremental candidates '
         'check all, D0-2, D3 and at least three fold groups, D4, late, weighted and gap '
         'alongside direct contact contribution.')


def forecast(b,d,day,h):
    def norm(x):
        return np.stack([zscore(b,v) for v in x])
    tree={alg:norm(load(d,alg,day,h)) for alg in ALGS}
    att=norm([attention(d,'augment',seed,day,h).astype(float).mean(1) for seed in A_SEEDS])
    return tree,att


def choose(b,s,x,nn):
    centers=np.stack([m.mean(0) for m in x.values()])
    tree=centers.mean(0)
    net=nn.mean(0)
    group=np.concatenate([centers,net[None]],0)
    equal=.5*tree+.5*net
    weighted=group.mean(0)
    def accept(net,q):
        return vote(b,s,.04*net,q)
    return dict(xgb=centers[0],cat=centers[1],lgb=centers[2],trees=tree,network=net,
                equal=equal,weighted=weighted,median=np.median(group,0),
                xg_vote=accept(x['xgb'],2),cat_vote=accept(x['cat'],2),lgb_vote=accept(x['lgb'],2),
                tree_vote=accept(centers,2),net_vote=accept(nn,2),
                equal_vote=accept(np.stack([tree,net]),2),quorum=accept(group,3),common=accept(group,4))


def run():
    data=Blocks('train')
    rows=[]
    def predict(b,a,s,gap):
        day=int(b.d.name)
        h=1 if gap else min(day,3)
        tree,net=forecast(b,data,day,h)
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        n=int((m.ideal>0).sum())
        for alg,x in {**tree,'attention':net}.items():
            for seed,v in zip([*(SEEDS if alg!='attention' else A_SEEDS),'mean'],[*x,x.mean(0)]):
                rows.append(dict(mode=alg,day='gap' if gap else day,seed=seed,n=n,ndcg=m.mean(v)))
        return choose(b,s,tree,net)
    report('v265/families.py',SPEC,OUT,NAMES,predict)
    pd.DataFrame(rows).to_csv(OUT/'seeds.csv',index=False)
    t=pd.read_csv(OUT/'vs_v248.csv')
    g=t.pivot(index='model',columns='period',values='candidate')[['0','1','2','3','4','all','late','gap']]
    g.to_csv(OUT/'models.csv')
    print(g.round(7).to_string(),flush=True)


if __name__=='__main__':
    run()
