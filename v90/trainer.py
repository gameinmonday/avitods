"""V89 price-conditioned DeepSets with a conditional utility head based on V85."""
from v89.peer import net,WINDOWS,ROOT,write,digest,np,argparse,json
import torch
from torch.nn import functional as F
from evaluate import PreparedNDCG
OUT=ROOT/'results_v90/utility'
SPEC={'primary':'peer','idea':'Keep the V89 price pools. Replace the auxiliary contact head by a soft target of linear gain / ideal DCG conditional on action (V85). Its log prediction also enters the main ranking logit at 35 percent strength. The original query cross-entropy is unchanged. V2 active-query training and seeds retained.',
 'schedule':WINDOWS,'seeds':list(net.SEEDS),'epochs':[3,4],'controls':'Rebuild the V81 score with a 50% share for the new DeepSets inside the DeepSets component, a full replacement, or only the ballot from the half blend. Compare standalone quality against both original and V89.',
 'gate':'Positive early, D3 (3/5 parts), D4, both raw and shifted overall and late vs V81. Stress for release.'}
class UtilityRanker(net.SetRanker):
    def forward(self,*xs):
        main,opened,conditional=super().forward(*xs)
        return main+.35*F.logsigmoid(conditional),opened,conditional

def fit_seed(data, seed, epochs, save_epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ranker = UtilityRanker(data.X["train"].shape[1], data.words, data.cat_sizes)
    dense = [p for n,p in ranker.named_parameters() if n != "words.weight"]
    opt = torch.optim.AdamW(dense, lr=.0008, weight_decay=.04)
    word_opt = torch.optim.SparseAdam(ranker.words.parameters(), lr=.00045)
    ema = [p.detach().clone() for p in dense]
    for epoch in range(1, epochs + 1):
        ranker.train()
        order = rng.permutation(data.active)
        for start in range(0,len(order),96):
            groups = order[start:start+96]
            rows, args = data.batch("train", groups)
            y = torch.from_numpy(data.y[rows].astype(np.float32))
            q = args[-4]
            g_max = len(groups)
            logits, open_logit, conditional = ranker(*args)
            raw = logits.clamp(-10,10)
            denom = torch.zeros(g_max).scatter_add_(0, q, raw.exp()).log()
            weight = y / torch.from_numpy(data.idcg[groups])[q]
            loss = -(weight * (raw - denom[q])).sum() / g_max
            # Auxiliary outcomes regularize the ranking trunk. A contact also counts as an open.
            open_loss = F.binary_cross_entropy_with_logits(open_logit, (y>0).float(), pos_weight=torch.tensor(5.))
            active=(y>0)
            utility=F.binary_cross_entropy_with_logits(conditional[active],weight[active])
            loss = loss + .20 * open_loss + .09 * utility
            opt.zero_grad(set_to_none=True)
            word_opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            word_opt.step()
            with torch.no_grad():
                for avg, p in zip(ema, dense):
                    avg.lerp_(p, .022)
        if epoch not in save_epochs:
            continue
        ranker.eval()
        with torch.no_grad():
            backup = [p.detach().clone() for p in dense]
            for p, avg in zip(dense, ema):
                p.copy_(avg)
            parts = []
            for start in range(0,len(data.predict_groups),160):
                _, args = data.batch(data.source, data.predict_groups[start:start+160])
                pred = ranker(*args)[0].numpy()
                parts.append(pred)
            result = np.concatenate(parts)
            for p, old in zip(dense, backup):
                p.copy_(old)
        assert np.isfinite(result).all() and len(result) == len(data.score_group)
        np.save(net.OUT / f"{data.key}_{seed}_ep{epoch}.npy", result)
        if data.key == "valid":
            score = data.metric.mean(result[data.tune])
            print(data.key, seed, epoch, round(score,7), flush=True)

def train(k):
    root=ROOT/WINDOWS[k]
    net.ROOT=ROOT if k=='day2' else root
    out=OUT/k;out.mkdir(parents=True,exist_ok=True)
    net.OUT=out
    mode='valid' if k=='late' else 'fold2' if k=='day2' else 'test'
    data=net.Split(mode)
    info={}
    for part,old in data.location.items():
        starts=data.starts[part]
        assert np.all(np.minimum.reduceat(old,starts)==np.maximum.reduceat(old,starts))
        info[part]={'queries':int(len(starts)),'rows':int(len(old))}
    for j,seed in enumerate(net.SEEDS):
        for part in data.location:
            raw=np.load(root/f'cache/X_{part}.npy',mmap_mode='r')[:,1]
            ids=1+np.floor(np.log(np.maximum(np.nan_to_num(raw),1.).astype(float))/np.log(1.6)+j/3).astype(np.int32)
            ids[~(raw>0)]=0
            data.location[part]=ids
        fit_seed(data,seed,4,[3,4])
        print(k,'seed',seed,'complete',flush=True)
    result=net.combine(data,[3,4])
    np.save(out/'pred.npy',result)
    write(out/'run.json',dict(input=info,active_train=len(data.active),predicted=len(result),sha256=digest(out/'pred.npy'),stage=k))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('steps',nargs='+',choices=list(WINDOWS)+['freeze'])
    for k in p.parse_args().steps:
        design=dict(SPEC,sha256=digest(ROOT/'v90/trainer.py'),parent_sha256=digest(ROOT/'v2/neural_deepset.py'))
        if k=='freeze':
            write(OUT/'training.json',design)
        else:
            assert design==json.loads((OUT/'training.json').read_text())
            train(k)
