"""Supervised Russian search/title metric with in-list hard negatives. Inference uses only text."""
import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import zlib

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "v4"
WORK = OUT / "metric_learning_cache"
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, blend_scores, group_starts, paired_delta

TOKEN = re.compile(r"[a-zа-яё]+|\d+(?:[.,]\d+)?", re.I)
SEEDS = (113, 907)
CHECKPOINTS = (2, 3)
DIM = 64
NAVECDIM = 48
LEXDIM = DIM - NAVECDIM


def arr(base, name):
    return np.load(base / f"{name}.npy", mmap_mode="r")


def documents(base, part):
    directory = base / "nn_cache"
    return {col:(arr(directory, f"{part}_{col}"), arr(directory, f"{col}_words")) for col in ("query","title")}


def prepare(base, stage):
    """Match earlier surface forms to v1's immutable lexical IDs, without using action labels."""
    from navec import Navec
    import pymorphy3
    source = base / "data/train.csv.gz"
    token_data = documents(base, "train")
    vocab_size = int((base / "nn_cache/vocab_size").read_text())
    forms = [Counter() for _ in range(vocab_size)]
    seen = {key:np.zeros(len(table),dtype=bool) for key,(_, table) in token_data.items()}
    at = 0
    early_titles = 0
    for frame in pd.read_csv(source, usecols=["query","title","day"], chunksize=90000, keep_default_na=False):
        allowed = frame.day.to_numpy() < 3 if stage=="valid" else np.ones(len(frame),dtype=bool)
        eligible = np.flatnonzero(allowed)
        for key,(doc_id,table) in token_data.items():
            unique, first = np.unique(doc_id[at+eligible], return_index=True)
            take = ~seen[key][unique]
            unique = unique[take]
            if key=="title":
                early_titles += len(unique)
            seen[key][unique] = True
            raw = frame[key].to_numpy()[eligible[first[take]]]
            ids = table[unique]
            for s, terms in zip(raw, ids):
                surface = TOKEN.findall(s.lower().replace("ё","е"))
                for i,word in zip(terms,surface):
                    if i>1:
                        forms[i][word] += 1
        at += len(frame)
        if early_titles >= 260000:
            break

    model_path = ROOT/"v2/models/navec_hudlit.tar"
    with model_path.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest() != "0a89ec8198d0ae9ee3bbb31bbf2c0115bf033e56a337b74d6ca1fe5623165446":
            raise ValueError("Unexpected Navec model checksum")
    navec = Navec.load(str(model_path))
    morph = pymorphy3.MorphAnalyzer()
    vocab = navec.vocab.word_ids
    dense = np.zeros((vocab_size,300),dtype=np.float32)
    chars = np.zeros((vocab_size,LEXDIM),dtype=np.float32)
    rng = np.random.default_rng(1284)
    gram_vectors = rng.normal(size=(32768,LEXDIM)).astype(np.float32)
    counts = np.zeros(vocab_size,dtype=np.int32)
    for i,variants in enumerate(forms):
        counts[i] = variants.total()
        if not variants:
            continue
        most = variants.most_common(3)
        gram_word = most[0][0]
        if len(gram_word)>5 and not gram_word[0].isdigit():
            gram_word=gram_word[:5]
        padded = "^"+gram_word+"$"
        grams = [padded[k:k+3] for k in range(max(1,len(padded)-2))]
        grams.append(padded)
        hashes = [zlib.crc32(g.encode())%len(gram_vectors) for g in grams]
        chars[i] = gram_vectors[hashes].mean(0)
        for word,n in most:
            found = vocab.get(word)
            if found is None and len(word)>2 and word[0]>="а":
                lemma=morph.parse(word)[0].normal_form.replace("ё","е")
                found=vocab.get(lemma)
            if found is not None:
                vector=navec.pq[found]
                dense[i]+=np.sqrt(n)*vector/max(np.linalg.norm(vector),1e-10)
    norm=np.linalg.norm(dense,axis=1)
    known=norm>0
    dense[known] /= norm[known,None]
    # Remove the common mean and soften the dominance of huge principal directions.
    dens = dense[known] - dense[known].mean(0,keepdims=True)
    cov = dens.T @ dens / len(dens)
    eig,rot = np.linalg.eigh(cov)
    projection = rot[:,-NAVECDIM:] / np.maximum(eig[-NAVECDIM:],1e-7)**.25
    projected = dens @ projection
    projected /= np.maximum(np.linalg.norm(projected,axis=1,keepdims=True),1e-8)
    chars /= np.maximum(np.linalg.norm(chars,axis=1,keepdims=True),1e-8)
    encoded=np.zeros((vocab_size,DIM),dtype=np.float32)
    encoded[known,:NAVECDIM] = projected
    encoded[:,NAVECDIM:] = chars * np.where(known[:,None],.42,1.)
    encoded[:2]=0
    df=np.clip(np.log((early_titles+1)/(counts+4)),.9,8).astype(np.float32)
    df[:2]=0
    np.save(WORK/f"init_{stage}.npy",encoded)
    np.save(WORK/f"idf_{stage}.npy",df)
    print("prepared",stage,"early titles",early_titles,"Navec types",int(known.sum()),
          "covered token occurrence rate",float(counts[known].sum()/counts.sum()),flush=True)


def run(stage):
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base = ROOT/"fold2" if stage=="early" else ROOT
    train_docs = documents(base,"train")
    predict_part = "train" if stage=="valid" else "test"
    test_docs = train_docs if stage=="valid" else documents(base,"test")
    day = arr(base/"cache","day_train")
    tr_group = arr(base/"cache","g_train")
    starts = group_starts(tr_group)
    size = np.diff(np.r_[starts,len(day)])
    fit = day<3 if stage=="valid" else np.ones(len(day),dtype=bool)
    y = np.zeros(len(day),dtype=np.uint8)
    y[fit] = arr(base/"cache","y_train")[fit]
    pos = np.add.reduceat(y>0,starts,dtype=np.int32)
    contact = np.add.reduceat(y==3,starts,dtype=np.int32)
    discount = np.r_[0,(1/np.log2(np.arange(2,12))).cumsum()]
    ideal = (discount[np.minimum(pos,10)] + 2*discount[np.minimum(contact,10)]).astype(np.float32)
    active = np.flatnonzero(fit[starts] & (pos>0) & (pos<size))
    output_rows=(np.flatnonzero(day>=3) if stage=="valid" else np.arange(len(test_docs["query"][0])))
    names=json.loads((base/"cache/names.json").read_text())
    semantic_names=json.loads((base/"cache/pretrained_names.json").read_text())
    hard_pctr=np.array(arr(base/"cache","X_train")[:,names.index("pctr_pct")])
    semantic=arr(base/"cache","pretrained_train")
    hard_sem=(.6*semantic[:,semantic_names.index("navec_pool_pct")] +
              .4*semantic[:,semantic_names.index("navec_maxsim_pct")])
    del semantic
    initial=torch.from_numpy(np.load(WORK/f"init_{stage}.npy"))
    idf=torch.from_numpy(np.load(WORK/f"idf_{stage}.npy"))

    class Tower(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention=nn.Linear(DIM,1,bias=False)
            nn.init.zeros_(self.attention.weight)
            self.position=nn.Parameter(torch.tensor(.22))
            self.adapter=nn.Sequential(nn.Linear(DIM*2+16,80),nn.LayerNorm(80),nn.SiLU(),nn.Dropout(.12),
                                       nn.Linear(80,DIM))
            nn.init.normal_(self.adapter[-1].weight,0,.009)
            nn.init.zeros_(self.adapter[-1].bias)

        def forward(self, vectors, weights, residual):
            # Two pooling views share a projected Navec/character space. The second
            # learns lexical salience and the influence of early title/query positions.
            mask=weights>0
            wt=(weights.clamp_min(.01)**.65)*mask
            fixed=torch.bmm(wt.unsqueeze(1),vectors).squeeze(1)/wt.sum(1,keepdim=True).clamp_min(.01)
            order=torch.arange(vectors.shape[1],dtype=torch.float32)
            log_attention=self.attention(vectors).squeeze(-1).clamp(-4,4)-self.position*order.log1p()
            learned_wt=wt*log_attention.exp()
            pool=torch.bmm(learned_wt.unsqueeze(1),vectors).squeeze(1)/learned_wt.sum(1,keepdim=True).clamp_min(.01)
            fixed=F.normalize(fixed)
            pool=F.normalize(pool)
            update=self.adapter(torch.cat((fixed,pool,residual),dim=1))
            return F.normalize(.55*fixed+.45*pool+.55*update,dim=1)

    class DualEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.frozen=nn.Embedding.from_pretrained(initial,freeze=True,padding_idx=0)
            self.residual=nn.EmbeddingBag(len(initial),16,mode="mean",padding_idx=0,sparse=True)
            nn.init.normal_(self.residual.weight,0,.05)
            with torch.no_grad(): self.residual.weight[0].zero_()
            self.q=Tower()
            self.t=Tower()

        def encode(self,role,tokens):
            tokens=tokens.masked_fill(tokens==1,0)
            tower=self.q if role=="query" else self.t
            return tower(self.frozen(tokens), idf[tokens], self.residual(tokens))

    def represented(net,data,role,rows):
        ids,table=data[role]
        unique,inverse=np.unique(ids[rows],return_inverse=True)
        token=torch.from_numpy(table[unique])
        return net.encode(role,token)[torch.from_numpy(inverse)]

    def batches(rng):
        train_batches=[]
        for n in np.unique(size[active]):
            chosen=rng.permutation(active[size[active]==n])
            for i in range(0,len(chosen),96):
                train_batches.append((chosen[i:i+96],int(n)))
        rng.shuffle(train_batches)
        return train_batches

    def choose(rows, rng):
        labels=y[rows]
        negative=labels==0
        # Every click/contact is kept. The two top lists and the random sample are
        # drawn independently and then deduplicated.
        keep=labels>0
        for proxy,limit in ((hard_pctr[rows],5),(hard_sem[rows],5),(rng.random(rows.shape),8)):
            ranked=np.argsort(np.where(negative,-np.nan_to_num(proxy),np.inf),axis=1,kind="stable")
            keep[np.arange(len(rows))[:,None],ranked[:,:limit]]=True
        return np.nonzero(keep)

    stored=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        torch.manual_seed(seed)
        net=DualEncoder()
        dense=[p for name,p in net.named_parameters() if p.requires_grad and name!="residual.weight"]
        optimizer=torch.optim.AdamW(dense,lr=.00085,weight_decay=.045)
        word_opt=torch.optim.SparseAdam(net.residual.parameters(),lr=.004)
        ema=[p.detach().clone() for p in dense]
        for epoch in range(1,max(CHECKPOINTS)+1):
            net.train()
            for group,n in batches(rng):
                rows=starts[group,None]+np.arange(n)[None,:]
                group_idx,item_idx=choose(rows,rng)
                selected=rows[group_idx,item_idx]
                ptr=torch.from_numpy(group_idx)
                q=represented(net,train_docs,"query",rows[:,0])
                t=represented(net,train_docs,"title",selected)
                logits=(q[ptr]*t).sum(1)/.13
                log_z=torch.zeros(len(group)).scatter_add_(0,ptr,logits.exp()).log()
                gain=torch.from_numpy(y[selected].astype(np.float32)/ideal[group][group_idx])
                loss=-(gain*(logits-log_z[ptr])).sum()/len(group)
                optimizer.zero_grad(set_to_none=True)
                word_opt.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                word_opt.step()
                with torch.no_grad():
                    for a,p in zip(ema,dense): a.lerp_(p,.025)
            if epoch not in CHECKPOINTS: continue
            net.eval()
            pred=np.empty(len(output_rows),dtype=np.float32)
            with torch.no_grad():
                backups=[p.detach().clone() for p in dense]
                for p,a in zip(dense,ema): p.copy_(a)
                for i in range(0,len(pred),4096):
                    subset=output_rows[i:i+4096]
                    q=represented(net,test_docs,"query",subset)
                    t=represented(net,test_docs,"title",subset)
                    pred[i:i+len(subset)]=(q*t).sum(1).numpy()
                for p,a in zip(dense,backups): p.copy_(a)
            if not np.isfinite(pred).all() or np.max(np.abs(pred))>1.00001:
                raise ValueError("Nonfinite or out-of-range cosine score")
            stored.append(pred)
            print("trained",stage,seed,epoch,flush=True)
    score=np.mean(stored,axis=0,dtype=np.float32)
    np.save(OUT/f"metric_learning_{stage}.npy",score)


def compare():
    day=arr(ROOT/"cache","day_train")
    use=day==3
    window=day[day>=3]==3
    group=arr(ROOT/"cache","g_train")[use]
    labels=arr(ROOT/"cache","y_train")[use]
    metric=PreparedNDCG(group,arr(ROOT/"cache","item_train")[use],labels)
    pred=arr(OUT,"metric_learning_valid")[window]
    incumbent=arr(ROOT/"v3","final_valid")[window]
    ref=metric.per_query(incumbent)
    report={"seeds":SEEDS,"epochs":CHECKPOINTS,"eligible":int(np.isfinite(ref).sum()),
            "day3_cosine":metric.mean(pred),"day3_v3":float(np.nanmean(ref)),"checks":{}}
    for w in (.05,.10,.20):
        qscore=metric.per_query(blend_scores(group,incumbent,pred,w))
        report["checks"][w]={"score":float(np.nanmean(qscore)),"delta":paired_delta(qscore,ref)}
    print(json.dumps(report),flush=True)
    (WORK/"day3.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["valid","early","test","compare"])
    args=parser.parse_args()
    WORK.mkdir(exist_ok=True,parents=True)
    if args.stage=="compare":
        compare()
    else:
        folder=ROOT/"fold2" if args.stage=="early" else ROOT
        if not (WORK/f"idf_{args.stage}.npy").exists():
            prepare(folder,args.stage)
            gc.collect()
        run(args.stage)
