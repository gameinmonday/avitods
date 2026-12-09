"""Learn a text-only teacher by reconstructing soft pCTR rankings on every training list."""
import argparse
import json
import os
from pathlib import Path
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from neural_deepset import ROOT, Split, features, standardize_by_query, blend_scores, paired_delta, torch, nn, F

OUT = ROOT / "v2" / "pctr_neural"


class Teacher(nn.Module):
    def __init__(self, corpus_size, lexical_size):
        super().__init__()
        dim = 20
        self.word = nn.EmbeddingBag(corpus_size, dim, mode="mean", padding_idx=0, sparse=True)
        nn.init.normal_(self.word.weight, 0, .18)
        with torch.no_grad():
            self.word.weight[0].zero_()
        self.transform = nn.Sequential(nn.Linear(dim*4+lexical_size, 56), nn.LayerNorm(56),
                                       nn.SiLU(), nn.Dropout(.10), nn.Linear(56,15), nn.Tanh())
        self.out = nn.Linear(15,1)

    def forward(self, query, title, lexical):
        q, t = self.word(query), self.word(title)
        z = self.transform(torch.cat((q,t, q*t, (q-t).abs(), lexical),dim=1))
        score = self.out(z).flatten()
        return torch.cat((score[:,None], z),dim=1)


class ActionRanker(nn.Module):
    def __init__(self, numeric_size, cat_sizes):
        super().__init__()
        self.cats = nn.ModuleList(nn.Embedding(n,6,padding_idx=0) for n in cat_sizes)
        dim = numeric_size + len(cat_sizes)*6 + 16
        self.net = nn.Sequential(nn.Linear(dim,80),nn.LayerNorm(80),nn.SiLU(),nn.Dropout(.17),
                                 nn.Linear(80,40),nn.SiLU(),nn.Dropout(.13),nn.Linear(40,1))
        self.skip = nn.Linear(dim,1)

    def forward(self, x, cats, text, p):
        y = torch.cat([x, text, *[e(cats[:,i]) for i,e in enumerate(self.cats)]],dim=1)
        return (self.net(y)+self.skip(y)).flatten() + .25 * p + .15 * text[:,0]


def rows_for(d, part, groups):
    sizes=d.sizes[part][groups]
    q=np.repeat(np.arange(len(groups)),sizes)
    rows=(d.starts[part][groups]-(sizes.cumsum()-sizes))[q]+np.arange(len(q))
    return rows,torch.from_numpy(q)


def run(stage, teacher_only=False):
    d=Split(stage)
    path=ROOT/"fold2" if stage=="fold2" else ROOT
    days=d.day
    fit=np.flatnonzero(days[d.starts["train"]]<3) if stage=="valid" else np.arange(len(d.starts["train"]))
    rng=np.random.default_rng(433)
    torch.manual_seed(433)
    parts=list(d.X)
    names=json.loads((path/"cache"/"text_names.json").read_text())
    # Pair similarities have bounded scales, so they require no fitted corpus normalization.
    wanted=["txt_literal_query_coverage","txt_stem_query_coverage","txt_stem_title_precision",
            "txt_idf_prefix_query_coverage","txt_ordered_stem_coverage","txt_first_title_word_matches",
            "txt_trigram_jaccard","txt_trigram_query_coverage","txt_number_coverage","txt_model_coverage"]
    lexical={p:np.nan_to_num(np.load(path/"cache"/f"text_{p}.npy",mmap_mode="r")[:,[names.index(c) for c in wanted]]).clip(-1,1)
             for p in parts}
    teacher=Teacher(d.words,len(wanted))
    dense=[p for n,p in teacher.named_parameters() if n!="word.weight"]
    opt=torch.optim.AdamW(dense,lr=.002,weight_decay=.025)
    sparse=torch.optim.SparseAdam(teacher.word.parameters(),lr=.009)
    def text_input(part,rows):
        words=[torch.from_numpy(t[c[rows]]) for t,c in zip(d.tables,d.ids[part])]
        return *words,torch.from_numpy(lexical[part][rows])
    # Each epoch visits every candidate, including search groups with zero actions.
    for epoch in range(3):
        teacher.train()
        order=rng.permutation(fit)
        for i in range(0,len(order),144):
            groups=order[i:i+144]
            rows,q=rows_for(d,"train",groups)
            target=torch.from_numpy(d.prior["train"][rows,0])
            ideal=torch.zeros(len(groups)).index_add_(0,q,target.exp())
            alpha=target.exp()/ideal[q]
            pred=teacher(*text_input("train",rows))[:,0].clamp(-8,8)
            denom=torch.zeros(len(groups)).index_add_(0,q,pred.exp()).log()
            loss=-(alpha*(pred-denom[q])).sum()/len(groups)+.12*F.smooth_l1_loss(pred,target)
            opt.zero_grad(set_to_none=True)
            sparse.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sparse.step()
        print(stage,"pCTR pretrain",epoch+1,"queries",len(fit),"rows",d.sizes["train"][fit].sum(),flush=True)
    rep={}
    teacher.eval()
    with torch.no_grad():
        for part in parts:
            rep[part]=np.empty((len(d.X[part]),16),dtype=np.float16)
            for i in range(0,len(rep[part]),8192):
                rows=np.arange(i,min(i+8192,len(rep[part])))
                rep[part][rows]=teacher(*text_input(part,rows)).numpy()
    target_rows=np.flatnonzero(days>=3) if stage=="valid" else np.arange(len(rep["test"]))
    text_prior=rep[d.source][target_rows,0].astype(np.float32)
    np.save(OUT/f"teacher_{stage}.npy",text_prior)
    if teacher_only:
        return
    model=ActionRanker(d.X["train"].shape[1],d.cat_sizes)
    train_opt=torch.optim.AdamW(model.parameters(),lr=.0009,weight_decay=.04)
    ema=[p.detach().clone() for p in model.parameters()]
    def action_input(part,rows):
        return (torch.from_numpy(d.X[part][rows].astype(np.float32)/32),torch.from_numpy(d.cats[part][rows]),
                torch.from_numpy(rep[part][rows].astype(np.float32)),torch.from_numpy(d.prior[part][rows,0]))
    load_choice = json.loads((OUT/"choice.json").read_text()) if stage!="valid" else None
    epochs=[1,2,3,4] if stage=="valid" else load_choice["epochs"]
    for epoch in range(1,max(epochs)+1):
        model.train()
        order=rng.permutation(d.active)
        for i in range(0,len(order),96):
            groups=order[i:i+96]
            rows,q=rows_for(d,"train",groups)
            p=model(*action_input("train",rows)).clamp(-9,9)
            denom=torch.zeros(len(groups)).index_add_(0,q,p.exp()).log()
            w=torch.from_numpy(d.y[rows].astype(np.float32))/torch.from_numpy(d.idcg[groups])[q]
            loss=-(w*(p-denom[q])).sum()/len(groups)
            train_opt.zero_grad(set_to_none=True)
            loss.backward()
            train_opt.step()
            with torch.no_grad():
                for average, parameter in zip(ema, model.parameters()):
                    average.lerp_(parameter, .02)
        if epoch not in epochs:
            continue
        model.eval()
        with torch.no_grad():
            backup=[p.detach().clone() for p in model.parameters()]
            for parameter, average in zip(model.parameters(), ema):
                parameter.copy_(average)
            pred=np.empty(len(target_rows),dtype=np.float32)
            for i in range(0,len(pred),8192):
                rows=target_rows[i:i+8192]
                pred[i:i+len(rows)]=model(*action_input(d.source,rows)).numpy()
            for parameter, original in zip(model.parameters(), backup):
                parameter.copy_(original)
        np.save(OUT/f"action_{stage}_ep{epoch}.npy",pred)
        if stage == "valid":
            print(stage, "actions", epoch, d.metric.mean(pred[d.tune]), flush=True)
    def combine(epochs):
        return np.mean(np.stack([standardize_by_query(d.score_group,np.load(OUT/f"action_{stage}_ep{e}.npy"))
                                 for e in epochs]),axis=0).astype(np.float32)
    if stage=="valid":
        deep=np.load(ROOT/"v2"/"neural"/"pred_valid.npy")
        baseline=blend_scores(d.score_group,d.previous,deep,.25)
        b=d.metric.per_query(baseline[d.tune])
        teacher_trials = {}
        for teacher_weight in (.05, .10, .20):
            mixed = blend_scores(d.score_group, baseline, text_prior, teacher_weight)
            per_query = d.metric.per_query(mixed[d.tune])
            teacher_trials[teacher_weight] = (float(np.nanmean(per_query)), paired_delta(per_query, b))
        best_weight = max(teacher_trials, key=lambda w: teacher_trials[w][0])
        score, effect = teacher_trials[best_weight]
        teacher_report = {"weight": best_weight, "day3": score, "baseline_day3": float(np.nanmean(b)),
                          "delta": effect, "teacher_alone": d.metric.mean(text_prior[d.tune])}
        (OUT / "teacher_choice.json").write_text(json.dumps(teacher_report, indent=2))
        trials=[]
        for eps in ((1,2),(2,3),(3,4)):
            pred=combine(eps)
            for weight in (.12,.25,.5):
                mixed=blend_scores(d.score_group,baseline,pred,weight)
                m=d.metric.per_query(mixed[d.tune])
                trials.append((float(np.nanmean(m)),eps,weight,paired_delta(m,b)))
        score,epochs,weight,delta=max(trials,key=lambda t:t[0])
        choice={"epochs":epochs,"weight":weight,"day3_new":score,"day3_baseline":float(np.nanmean(b)),
                "teacher_day3":d.metric.mean(text_prior[d.tune]),"candidate_day3":d.metric.mean(combine(epochs)[d.tune]),"delta":delta}
        (OUT/"choice.json").write_text(json.dumps(choice,indent=2))
        print(json.dumps(choice),flush=True)
    np.save(OUT/f"pred_{stage}.npy",combine(epochs))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["valid","fold2","test"])
    OUT.mkdir(exist_ok=True,parents=True)
    parser.add_argument("--teacher-only", action="store_true", help="Export pCTR teacher scores and finish.")
    opts = parser.parse_args()
    run(opts.stage, opts.teacher_only)
