"""Neural pairwise tournament trained with top-ten LambdaLoss on contiguous query lists."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "v3"
CACHE = OUT / "pair_data"
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, blend_scores, group_starts, paired_delta, standardize_by_query

COLUMNS = {
    "X": """pctr_z pctr_pct pctr pctr_group_median pctr_group_std pctr_fraction_best price item_age_days price_pct
            price_z price_group_std price_group_median item_age_days_pct item_age_days_group_median query_size
            location_id_share location_id_is_modal location_id_max_share location_id_nunique location_pctr_pct
            user_known user_history_present user_views_7d user_item_views_7d user_logcat_views_7d user_item_hours_since_view
            user_logcat_hours_since_view user_logcat_view_share_7d price_vs_user_logcat_median_7d
            abs_price_vs_user_logcat_median seen_item_share user_logcat_views_7d_any_fraction""".split(),
    "text": """txt_title_len txt_query_words txt_title_words txt_title_digit_frac txt_stem_query_coverage
            txt_idf_prefix_query_coverage txt_stem_title_precision txt_ordered_stem_coverage txt_first_query_word_position
            txt_equals_flat_query txt_trigram_title_precision txt_trigram_jaccard txt_number_coverage txt_model_coverage""".split(),
    "relative": None,
    "context": """ctx_peer_extra_term_frequency ctx_top_quarter_term_lift ctx_peer_term_pctr ctx_best_other_title_jaccard
            ctx_title_duplicate_fraction ctx_peer_term_price_difference""".split(),
    "latent": ["latent_idf_mean_cos","latent_idf_best_query","latent_idf_best_title"],
    "pretrained": """navec_pool_cosine navec_query_maxsim navec_title_maxsim navec_unmatched_query_maxsim
            navec_pool_pct navec_maxsim_pct""".split(),
    "history_context": None,
    "offer_shape": ["posting_within_hour_log_count","price_round_digits","price_nearest_other_log_gap","price_smaller_match_fraction"],
}
SEEDS = (631,2077)


def load(path):
    return np.load(path,mmap_mode="r")


def source_root(stage):
    return ROOT/"fold2" if stage=="early" else ROOT


def prepare(stage):
    base = source_root(stage)
    day = load(base/"cache/day_train.npy")
    fit = np.flatnonzero(day<3) if stage=="valid" else np.arange(len(day))
    sample = np.sort(np.random.default_rng(664).choice(fit,min(48000,len(fit)),replace=False))
    splits = ["train"] if stage=="valid" else ["train","test"]
    length = {s:len(load(base/"cache"/f"g_{s}.npy")) for s in splits}
    blocks = []
    for block, chosen in COLUMNS.items():
        folder = base / ("v2/cache" if block in ("offer_shape","history_context") else "cache")
        names = json.loads((folder/("names.json" if block=="X" else f"{block}_names.json")).read_text())
        names_used = names if chosen is None else chosen
        blocks.append((block,folder,names,names_used))
    cols = sum(len(b[3]) for b in blocks)
    out = {s:np.lib.format.open_memmap(CACHE/f"x_{stage}_{s}.npy","w+",dtype=np.int8,shape=(n,cols))
           for s,n in length.items()}
    quantiles=np.array([0,.001,.01,.05,.1,.25,.5,.75,.9,.95,.99,.999,1.])
    levels=np.array([-87,-69,-54,-40,-32,-18,0,18,32,40,54,69,87])
    at = 0
    cat_sizes = []
    for block,folder,names,used in blocks:
        train=load(folder/f"{block}_train.npy")
        keys=[names.index(c) for c in used]
        sample_values=train[np.ix_(sample,keys)]
        transforms=[]
        for vals in sample_values.T:
            vals=vals[np.isfinite(vals)]
            kn=np.quantile(vals,quantiles) if len(vals) else np.array([0])
            uniq,first,counts=np.unique(kn,return_index=True,return_counts=True)
            centres=[float(np.mean(levels[i:i+n])) for i,n in zip(first,counts)]
            transforms.append((uniq,centres))
        if block=="X":
            catkeys=[names.index("category"),names.index("location_id")]
            known=[]
            for j in catkeys:
                uniq,n=np.unique(train[sample,j],return_counts=True)
                known.append(uniq[(n>=2)&np.isfinite(uniq)])
            cat_sizes=[len(i)+1 for i in known]
        del train
        for split in splits:
            data=load(folder/f"{block}_{split}.npy")
            if block=="X":
                cats=np.lib.format.open_memmap(CACHE/f"cat_{stage}_{split}.npy","w+",dtype=np.int32,shape=(len(data),2))
            for i in range(0,len(data),100000):
                chunk=data[i:i+100000]
                for j,(key,(knots,centres)) in enumerate(zip(keys,transforms)):
                    col=chunk[:,key]
                    v=np.interp(col,knots,centres)
                    v[~np.isfinite(col)]=-110
                    out[split][i:i+len(chunk),at+j]=np.rint(v).astype(np.int8)
                if block=="X":
                    for j,k in enumerate(catkeys):
                        val=chunk[:,k]
                        pos=np.searchsorted(known[j],val)
                        match=known[j][pos.clip(0,len(known[j])-1)]==val
                        cats[i:i+len(chunk),j]=np.where(match,1+pos,0)
                del chunk
            if block=="X":
                cats.flush()
                del cats
            del data
        at+=len(used)
        gc.collect()
    for a in out.values():a.flush()
    (CACHE/f"meta_{stage}.json").write_text(json.dumps(cat_sizes))
    print("prepared",stage,length,cols,cat_sizes,flush=True)


def fit(stage):
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base=source_root(stage)
    source="train" if stage=="valid" else "test"
    parts=sorted(set(["train",source]))
    x={s:load(CACHE/f"x_{stage}_{s}.npy") for s in parts}
    cat={s:load(CACHE/f"cat_{stage}_{s}.npy") for s in parts}
    cat_sizes=json.loads((CACHE/f"meta_{stage}.json").read_text())
    day=load(base/"cache/day_train.npy")
    original_y=load(base/"cache/y_train.npy")
    if stage=="valid":
        train_rows=day<3
        y=np.zeros(len(day),dtype=np.uint8)
        y[train_rows]=original_y[train_rows]
    else:
        y=original_y
    grp={s:load(base/"cache"/f"g_{s}.npy") for s in parts}
    st={s:group_starts(grp[s]) for s in parts}
    sizes={s:np.diff(np.r_[st[s],len(grp[s])]) for s in parts}
    pos=np.add.reduceat(y>0,st["train"],dtype=np.int32)
    contacts=np.add.reduceat(y==3,st["train"],dtype=np.int32)
    disc=np.r_[0,(1/np.log2(np.arange(2,12))).cumsum()]
    ideal=(disc[pos.clip(max=10)]+2*disc[contacts.clip(max=10)]).astype(np.float32)
    active_mask=(pos>0)&(sizes["train"]>1)
    if stage=="valid": active_mask &= day[st["train"]]<3
    active=np.flatnonzero(active_mask)
    pred_groups=np.flatnonzero(day[st["train"]]>=3) if stage=="valid" else np.arange(len(st[source]))
    pick=day>=3 if stage=="valid" else np.ones(len(grp[source]),bool)
    query=grp[source][pick]
    discount=torch.from_numpy(np.where(np.arange(100)<10,1/np.log2(np.arange(2,102)),0).astype(np.float32))
    width=x["train"].shape[1]

    class PairRanker(nn.Module):
        def __init__(self):
            super().__init__()
            self.cats=nn.ModuleList(nn.Embedding(n,5,padding_idx=0) for n in cat_sizes)
            self.bottom=nn.Sequential(nn.Linear(width+10,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.16),
                                      nn.Linear(64,40),nn.SiLU(),nn.Dropout(.10))
            self.utility=nn.Linear(40,1)
            self.modes=nn.Linear(40,16)
            self.direct=nn.Linear(width,1)

        def forward(self,v,c):
            cat_cols=[emb(c[:,:,i]) for i,emb in enumerate(self.cats)]
            h=self.bottom(torch.cat([v,*cat_cols],dim=-1))
            s=(self.utility(h)+self.direct(v)).squeeze(-1)+.32*v[:,:,0]
            a,b=self.modes(h).tanh().chunk(2,dim=-1)
            raw=torch.bmm(a,b.transpose(1,2))
            pair=s[:,:,None]-s[:,None,:]+.65*(raw-raw.transpose(1,2))
            # The panel emphasizes items near the top while retaining every possible rival.
            opponents=.5*torch.softmax(.75*v[:,:,0],dim=1)+.5/v.shape[1]
            win=torch.bmm(pair.sigmoid(),opponents.unsqueeze(-1)).squeeze(-1)
            aggregate=torch.logit(win.clamp(.001,.999))
            return pair,aggregate

    def batches(part,groups,rng=None):
        pieces=[]
        lengths=sizes[part][groups]
        for n in np.unique(lengths):
            group=groups[lengths==n]
            if rng is not None:group=rng.permutation(group)
            bs=96 if rng is not None else 180
            pieces.extend((group[i:i+bs],int(n)) for i in range(0,len(group),bs))
        if rng is not None:rng.shuffle(pieces)
        return pieces

    def input_for(part,gg,n):
        rows=st[part][gg,None]+np.arange(n)[None,:]
        v=torch.from_numpy(x[part][rows].astype(np.float32)/32)
        c=torch.from_numpy(cat[part][rows])
        return rows,v,c

    candidates=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        torch.manual_seed(seed)
        net=PairRanker()
        opt=torch.optim.AdamW(net.parameters(),lr=.0009,weight_decay=.045)
        average=[p.detach().clone() for p in net.parameters()]
        for epoch in range(1,4):
            net.train()
            for group,n in batches("train",active,rng):
                rows,v,c=input_for("train",group,n)
                target=torch.from_numpy(y[rows].astype(np.float32))
                pair,score=net(v,c)
                # The metric delta is held fixed for a LambdaRank gradient update.
                with torch.no_grad():
                    sorted_items=torch.argsort(score,dim=1,descending=True,stable=True)
                    rank=torch.argsort(sorted_items,dim=1)
                    position=discount[rank]
                    gain=(target[:,:,None]-target[:,None,:]).clamp_min(0)
                    norm=torch.from_numpy(ideal[group])
                    delta=gain*(position[:,:,None]-position[:,None,:]).abs()/norm[:,None,None]
                    # Make the normalization per query, so long lists do not dominate short ones.
                    # A light floor supplies gradients for swaps below rank ten.
                    pair_weight=delta + .035*gain/norm[:,None,None]
                pair_loss=(F.softplus(-pair)*pair_weight).sum((1,2))/pair_weight.sum((1,2)).clamp_min(1)
                list_weight=target/torch.from_numpy(ideal[group])[:,None]
                auxiliary=-(list_weight*torch.log_softmax(score,dim=1)).sum(1)
                loss=(pair_loss+.18*auxiliary).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    for acc,p in zip(average,net.parameters()):
                        acc.lerp_(p,.018)
            if epoch==1:continue
            net.eval()
            result=np.empty(len(grp[source]),dtype=np.float32)
            with torch.no_grad():
                backup=[p.detach().clone() for p in net.parameters()]
                for p,mean in zip(net.parameters(),average):p.copy_(mean)
                for group,n in batches(source,pred_groups):
                    rows,v,c=input_for(source,group,n)
                    result[rows]=net(v,c)[1].numpy()
                for p,old in zip(net.parameters(),backup):p.copy_(old)
            pred=result[pick]
            candidates.append(standardize_by_query(query,pred).astype(np.float32))
            print("trained",stage,seed,epoch,flush=True)
    scores=np.mean(candidates,axis=0,dtype=np.float32)
    assert np.isfinite(scores).all()
    np.save(OUT/f"neural_pairs_{stage}.npy",scores)


def compare():
    day=load(ROOT/"cache/day_train.npy")
    ix=day==3
    mask=day[day>=3]==3
    g=load(ROOT/"cache/g_train.npy")[ix]
    it=load(ROOT/"cache/item_train.npy")[ix]
    y=load(ROOT/"cache/y_train.npy")[ix]
    metric=PreparedNDCG(g,it,y)
    candidate=load(OUT/"neural_pairs_valid.npy")[mask]
    baseline=load(OUT/"baseline_valid.npy")[mask]
    ref=metric.per_query(baseline)
    result={"day3_candidate":metric.mean(candidate),"day3_anchor":float(np.nanmean(ref)),"checks":{}}
    for w in (.15,.30):
        z=metric.per_query(blend_scores(g,baseline,candidate,w))
        result["checks"][w]={"score":float(np.nanmean(z)),"delta":paired_delta(z,ref)}
    print(json.dumps(result),flush=True)
    (OUT/"neural_pairs_choice.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["valid","early","test","compare"])
    p.add_argument("--prep-only",action="store_true")
    args=p.parse_args()
    CACHE.mkdir(exist_ok=True,parents=True)
    if args.stage=="compare":
        compare()
    else:
        if not (CACHE/f"meta_{args.stage}.json").exists():
            prepare(args.stage)
        if not args.prep_only:
            fit(args.stage)
