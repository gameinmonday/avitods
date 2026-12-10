"""Fit one signed pairwise utility regressor and permit one local V12 swap per search."""
from dataclasses import dataclass
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta, standardize_by_query
from v10.tiny_contacts import Features
from v12.text_margin import predict as text_margin

OUT = ROOT / "results_v15/neural_swap"
RECIPE = Path(__file__).with_name("neural_swap_spec.json")
CFG = json.loads(RECIPE.read_text())
DISCOUNT = np.r_[1/np.log2(np.arange(2,12)),0.,0.]
torch.set_num_threads(1)


@dataclass
class Input:
    group: np.ndarray
    item: np.ndarray
    blend: np.ndarray
    v12: np.ndarray
    x: np.ndarray
    prior: np.ndarray
    order: np.ndarray
    starts: np.ndarray
    lengths: np.ndarray
    rows: np.ndarray


def read(day):
    raw = Features(day, labels=False)
    split = raw.d
    part = "test" if day=="test" else "train"
    phrase = np.load(ROOT/f"results_v9/text/phrase_{part}.npy",mmap_mode="r")[split.rows]
    pctr = np.load(ROOT/f"cache/X_{part}.npy",mmap_mode="r")[split.rows,0]
    anchor = text_margin(split.group,split.item,raw.leader,phrase)
    zeros = np.maximum(1.-raw.p1-raw.p3,1e-8)
    prob = np.maximum(np.column_stack((zeros,raw.p1,raw.p3)),1e-8)
    entropy = -(prob*np.log(prob)).sum(1)
    z = lambda val: standardize_by_query(split.group,val)
    features = np.column_stack((split.z - z(anchor)[:,None],phrase,anchor-raw.leader,
                                z(np.sqrt(pctr)),pctr,z(np.log(prob[:,1])),z(np.log(prob[:,2])),
                                np.log(prob[:,2]/np.maximum(prob[:,1]+prob[:,2],1e-8))/3,
                                entropy,split.z.std(1),z(anchor)))
    starts = group_starts(split.group)
    lengths = np.diff(np.r_[starts,len(anchor)])
    mass = np.exp(.65*np.clip(anchor,-8,8))
    prior = mass / np.repeat(np.add.reduceat(mass,starts),lengths)
    order = np.lexsort((split.item,-anchor,split.group))
    return Input(split.group,split.item,raw.leader,anchor,features.clip(-5,5).astype("float32"),
                 prior.astype("float32"),order,starts,lengths,split.rows)


@dataclass
class Pairs:
    query: np.ndarray
    left: np.ndarray
    right: np.ndarray
    position: np.ndarray
    jump: np.ndarray
    discount_delta: np.ndarray


def pairs(d,training):
    pieces = []
    first = CFG["training_first_positions"] if training else CFG["test_first_positions"]
    for pos in first:
        for distance in CFG["distances"]:
            last = pos+distance
            discount = DISCOUNT[pos-1]-DISCOUNT[last-1]
            # Outside the cutoff both outcomes have zero marginal utility.
            if discount<=0: continue
            q = np.flatnonzero(d.lengths>=last)
            left_idx = d.starts[q]+pos-1
            right_idx = left_idx+distance
            left,right = d.order[left_idx],d.order[right_idx]
            if not training:
                keep = (d.v12[left]-d.v12[right]<=CFG["maximum_v12_score_gap"]) & (d.v12[left]>d.v12[right])
                for ix,row in ((left_idx,left),(right_idx,right)):
                    for step in (-1,1):
                        ix2 = np.clip(ix+step,0,len(d.order)-1)
                        adjacent = d.order[ix2]
                        tied = (adjacent!=row)&(d.group[adjacent]==d.group[row])&(d.v12[adjacent]==d.v12[row])
                        keep &= ~tied
                q,left,right = q[keep],left[keep],right[keep]
            n = len(q)
            pieces.append((q,left,right,np.full(n,pos),np.full(n,distance),np.full(n,discount)))
    return Pairs(*(np.concatenate(entry) for entry in zip(*pieces)))


def pair_inputs(d,p):
    left,right = d.x[p.left],d.x[p.right]
    differences = right-left
    midpoints = .5*(left+right)
    context = np.column_stack((midpoints, np.abs(differences).mean(1),
                                (p.position+p.jump/2-8)/5, p.jump-1, np.log1p(d.lengths[p.query])/4))
    return differences,context.astype("float32")


@dataclass
class Batch:
    diff: np.ndarray
    context: np.ndarray
    offset: np.ndarray
    scale: np.ndarray
    y: np.ndarray
    w: np.ndarray


def train_data(d,y):
    p = pairs(d,True)
    contacts = np.minimum(10,np.add.reduceat((y==3).astype(int),d.starts))
    opens = np.minimum(10-contacts,np.add.reduceat((y==1).astype(int),d.starts))
    prefix = np.r_[0,np.cumsum(DISCOUNT[:10])]
    idcg = 2*prefix[contacts]+prefix[opens+contacts]
    p = Pairs(*(v[idcg[p.query]>0] for v in vars(p).values()))
    diff,context = pair_inputs(d,p)
    # A common factor makes the squared-error gradient numerically convenient.
    offset = 25*(d.prior[p.right]-d.prior[p.left])
    scale = 25*np.sqrt(d.prior[p.left]*d.prior[p.right])
    target = 25*(y[p.right].astype(float)-y[p.left])/idcg[p.query]
    query_sum = np.bincount(p.query,weights=p.discount_delta,minlength=len(idcg))
    w = p.discount_delta/query_sum[p.query]
    return Batch(diff,context,offset,scale,target.astype("float32"),w.astype("float32"))


class SwapHead(nn.Module):
    def __init__(self,width,context_width):
        super().__init__()
        self.linear = nn.Linear(width,1,bias=False)
        self.nonlinear = nn.Sequential(nn.Linear(width+context_width,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.nonlinear[-1].weight)
        nn.init.zeros_(self.nonlinear[-1].bias)

    def forward(self,diff,context):
        plus = self.nonlinear(torch.cat((diff,context),1))
        minus = self.nonlinear(torch.cat((-diff,context),1))
        return CFG["correction_bound"]*torch.tanh(self.linear(diff).flatten()+.5*(plus-minus).flatten())


def fit(data):
    def stack(name):
        return torch.from_numpy(np.concatenate([getattr(d,name) for d in data]))
    diff,ctx,offset,scale,y,w = [stack(k) for k in vars(data[0])]
    w = w/w.mean()
    torch.manual_seed(CFG["seed"])
    model = SwapHead(diff.shape[1],ctx.shape[1])
    opt = torch.optim.AdamW(model.parameters(),lr=CFG["lr"],weight_decay=CFG["weight_decay"])
    rng = np.random.default_rng(CFG["seed"])
    for _ in range(CFG["epochs"]):
        sequence = rng.permutation(len(w))
        for lo in range(0,len(w),CFG["batch_pairs"]):
            i = sequence[lo:lo+CFG["batch_pairs"]]
            correction = model(diff[i],ctx[i])
            estimate = offset[i]+scale[i]*correction
            # Drop the parameter-independent y^2 term from weighted squared error.
            loss = (w[i]*(estimate.square()-2*y[i]*estimate+CFG["regularizer"]*correction.square())).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def apply(d,model):
    score = d.v12.copy()
    if model is None: return score, None
    p = pairs(d,False)
    diff,ctx = pair_inputs(d,p)
    correction = np.empty(len(diff),dtype=np.float32)
    with torch.inference_mode():
        for lo in range(0,len(diff),32768):
            s = slice(lo,lo+32768)
            correction[s] = model(torch.from_numpy(diff[s]),torch.from_numpy(ctx[s])).numpy()
    signed = d.prior[p.right]-d.prior[p.left]+np.sqrt(d.prior[p.left]*d.prior[p.right])*correction
    utility = p.discount_delta*signed
    options = np.flatnonzero(utility>CFG["minimum_expected_ndcg_gain"])
    # Stable deterministic tie order is earlier insertion, then shorter jump.
    order = options[np.lexsort((p.jump[options],p.position[options],-utility[options],p.query[options]))]
    selected = order[np.r_[True,p.query[order][1:]!=p.query[order][:-1]]] if len(order) else order
    left,right = p.left[selected],p.right[selected]
    score[left],score[right] = d.v12[right],d.v12[left]
    new_order = np.lexsort((d.item,-score,d.group))
    expected = d.order.copy()
    a = d.starts[p.query[selected]]+p.position[selected]-1
    b = a+p.jump[selected]
    expected[a],expected[b] = expected[b],expected[a]
    if not np.array_equal(new_order,expected): raise ValueError("Swap altered additional candidates")
    return score,Pairs(*(v[selected] for v in vars(p).values()))


def summary(df):
    return {"eligible":len(df),"v12":df.v12.mean(),"blend99":df.blend99.mean(),"candidate":df.candidate.mean(),
            "vs_v12":paired_delta(df.candidate,df.v12),"vs_blend99":paired_delta(df.candidate,df.blend99),
            "changed_ndcg_queries":int((np.abs(df.candidate-df.v12)>1e-14).sum())}


def run(production):
    OUT.mkdir(exist_ok=True,parents=True)
    spec_hash = hashlib.sha256(RECIPE.read_bytes()).hexdigest()
    reference = pd.read_csv(ROOT/"results_v12/text_margin/per_query.csv.gz",
                            usecols=["query_index","day","blend99","candidate"],float_precision="round_trip")
    earlier,frames,log = [],[],{}
    frozen = None
    optional_data = []
    begin = time.monotonic()
    for day in range(5):
        d = read(day)
        if day<=3:
            frozen = fit(earlier) if earlier else None
            if frozen is not None:
                torch.save(frozen.state_dict(), OUT/f"through_day{day-1}.pt")
        score,selected = apply(d,frozen)
        np.save(OUT/f"pred_day{day}.npy",score)
        # Load the present day's labels only after forecasting it.
        y = np.load(ROOT/"cache/y_train.npy",mmap_mode="r")[d.rows]
        metric = PreparedNDCG(d.group,d.item,y)
        good = metric.ideal > 0
        frame = pd.DataFrame({"day":day,"query_index":metric.group_ids[good],
                              "v12":metric.per_query(d.v12)[good],"blend99":metric.per_query(d.blend)[good],
                              "candidate":metric.per_query(score)[good]})
        expected = reference.loc[reference.day==day].set_index("query_index").loc[frame.query_index]
        np.testing.assert_allclose(frame[["v12","blend99"]],expected[["candidate","blend99"]],atol=2e-15,rtol=0.)
        empirical = np.zeros(len(d.starts))
        if selected is not None:
            live = metric.ideal[selected.query]>0
            ids = selected.query[live]
            delta = y[selected.right[live]].astype(float)-y[selected.left[live]]
            empirical[ids] = selected.discount_delta[live]*delta/metric.ideal[ids]
        np.testing.assert_allclose(frame.candidate-frame.v12,empirical[good],atol=2e-15,rtol=0)
        log[str(day)] = {**summary(frame),"swapped_all":0 if selected is None else len(selected.query),
                         "swapped_eligible":0 if selected is None else int((metric.ideal[selected.query]>0).sum()),
                         "train_days":CFG["fit_for_scored_day"][str(day)],"queries":len(d.starts)}
        print(json.dumps({str(day):log[str(day)]}),flush=True)
        frames.append(frame)
        if day<=2: earlier.append(train_data(d,y))
        elif production: optional_data.append(train_data(d,y))
    all_rows = pd.concat(frames,ignore_index=True)
    all_rows.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    report = {"days":log,"all":summary(all_rows),"forward":summary(all_rows[all_rows.day>0]),
              "days3_4":summary(all_rows[all_rows.day>=3]),"parameters":sum(p.numel() for p in frozen.parameters()),
              "recipe_sha256":spec_hash,"training_pairs_per_day":[len(v.y) for v in earlier],"seconds":time.monotonic()-begin}
    (OUT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if production:
        model = fit(earlier+optional_data)
        forecast, _ = apply(read("test"),model)
        np.save(OUT/"pred_test.npy",forecast)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--production",action="store_true")
    run(cli.parse_args().production)
