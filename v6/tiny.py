"""Small, randomly initialized, typed search-impression model. Operates on raw contest CSVs."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
if __package__:
    from .tiny_data import WORD_BUCKETS, CHAR_BUCKETS, Q_LEN, T_LEN, csv_data, prepare_frame
    from .tiny_train import fit
else:
    from tiny_data import WORD_BUCKETS, CHAR_BUCKETS, Q_LEN, T_LEN, csv_data, prepare_frame
    from tiny_train import fit

FORMAT = "typed-tiny-ranker/1"
DEFAULTS = {"seed":20262,"epochs":3,"batch_rows":4096,"lr":.0012,"threads":2}


class TinyRanker(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.word=nn.Embedding(WORD_BUCKETS+1,12,padding_idx=0)
        self.char=nn.Embedding(CHAR_BUCKETS+1,8,padding_idx=0)
        self.token=nn.Linear(20,12)
        self.category=nn.Embedding(65,4,padding_idx=0)
        self.location=nn.Embedding(513,4,padding_idx=0)
        self.text=nn.Sequential(nn.Linear(52,30),nn.LayerNorm(30),nn.SiLU(),nn.Dropout(.10),nn.Linear(30,16),nn.SiLU())
        self.teacher=nn.Linear(16,1)
        self.shared=nn.Sequential(nn.Linear(feature_count+16+8,60),nn.LayerNorm(60),nn.SiLU(),nn.Dropout(.12),
                                  nn.Linear(60,40),nn.SiLU(),nn.Dropout(.10))
        self.outputs=nn.Linear(40,2)
        self.direct=nn.Linear(feature_count,2,bias=False)
        with torch.no_grad():
            nn.init.normal_(self.word.weight,0,.24)
            nn.init.normal_(self.char.weight,0,.16)
            self.word.weight[0].zero_()
            self.char.weight[0].zero_()
            self.token.bias.zero_()
            self.outputs.bias.copy_(torch.tensor([-3.9,-3.6]))
            nn.init.normal_(self.direct.weight,0,.01)

    def tokens(self, ids):
        word=self.word(ids[:,:,0])
        chars=(self.char(ids[:,:,1])+self.char(ids[:,:,2]))*.5
        hidden=self.token(torch.cat([word,chars],dim=-1)).tanh()
        mask=ids[:,:,0] != 0
        hidden=hidden*mask.unsqueeze(2)
        pooled=hidden.sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        return F.normalize(hidden,dim=2),pooled,mask

    def forward(self, query, title, inverse, numerical, category):
        qw, qp, qm = self.tokens(query)
        tw, tp, tm = self.tokens(title)
        qw, qp, qm = qw[inverse], qp[inverse], qm[inverse]
        # Each query token can match a distinct title token at an arbitrary position.
        similarities=torch.bmm(qw,tw.transpose(1,2))
        by_q, nearest=similarities.masked_fill(~tm[:,None,:],-1.).max(dim=2)
        by_t=similarities.masked_fill(~qm[:,:,None],-1.).amax(dim=1)
        by_q=by_q*qm
        by_t=by_t*tm
        q_len=qm.sum(1).clamp_min(1)
        t_len=tm.sum(1).clamp_min(1)
        matched=tw.gather(1,nearest[:,:,None].expand(-1,-1,12))
        pair_tokens=(qw*matched*qm.unsqueeze(2)).sum(1)/q_len[:,None]
        alignment=torch.stack((by_q.sum(1)/q_len,by_t.sum(1)/t_len,
                               by_q.masked_fill(~qm,1.).amin(1)*qm.any(1),
                               by_q.amax(1)),dim=1)
        text=self.text(torch.cat((qp,tp,qp*tp,pair_tokens,alignment),dim=1))
        hidden=self.shared(torch.cat((numerical,text,self.category(category[:,0]),self.location(category[:,1])),dim=1))
        out=self.outputs(hidden)+self.direct(numerical)
        return out[:,0]+.32*numerical[:,0],out[:,1],self.teacher(text).flatten()


def forward_rows(model, data, rows):
    rows=np.asarray(rows)
    # Query text is shared within a search result list according to the contest schema.
    _,first,inverse=np.unique(data.group[rows],return_index=True,return_inverse=True)
    query_rows = data.q[rows]
    unique_queries = query_rows[first]
    if not np.array_equal(query_rows, unique_queries[inverse]):
        unique_queries = query_rows
        inverse = np.arange(len(rows))
    query=torch.from_numpy(unique_queries.astype(np.int32))
    title=torch.from_numpy(data.t[rows].astype(np.int32))
    numerical=torch.from_numpy(data.x[rows].astype(np.float32))
    categories=torch.from_numpy(data.cat[rows].astype(np.int32))
    return model(query,title,torch.from_numpy(inverse),numerical,categories)


def predict_proba(model, spec, data, rows=None, batch_size=4096):
    if list(data.names) != list(spec["features"]):
        raise ValueError("This checkpoint and numeric feature schema disagree")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if rows is None:
        rows=np.arange(len(data.group))
    coeff=spec["calibration"]
    result=np.empty((len(rows),3),dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for i in range(0,len(rows),batch_size):
            ix=rows[i:i+batch_size]
            open_log,contact_log,_=forward_rows(model,data,ix)
            opened=torch.sigmoid(open_log*coeff["open_slope"]+coeff["open_intercept"])
            contact=torch.sigmoid(contact_log*coeff["contact_slope"]+coeff["contact_intercept"])
            result[i:i+len(ix)]=torch.stack((1-opened,opened*(1-contact),opened*contact),dim=1).numpy()
    if not np.isfinite(result).all() or (result<0).any() or not np.allclose(result.sum(1),1.,atol=2e-6,rtol=0):
        raise ValueError("Invalid three-outcome probabilities")
    return result


def expected_gain(probabilities):
    return probabilities[:,1]+3*probabilities[:,2]


def train_checkpoint(data, mask, path, threads=2):
    if not np.isin(data.y[mask],(0,1,3)).all():
        raise ValueError("Every training row needs a target of 0, 1 or 3")
    cfg={**DEFAULTS,"threads":threads}
    torch.manual_seed(cfg["seed"])
    model=TinyRanker(len(data.names))
    start=perf_counter()
    calibration,diagnostics=fit(model,data,mask,cfg,forward_rows)
    spec={"format":FORMAT,"classes":[0,1,3],"features":list(data.names),"calibration":calibration,
          "settings":cfg,"tokenizer":{"word_buckets":WORD_BUCKETS,"char_buckets":CHAR_BUCKETS,
                                      "max_query_tokens":Q_LEN,"max_title_tokens":T_LEN},
          "parameters":sum(p.numel() for p in model.parameters()),"diagnostics":diagnostics}
    target=Path(path)
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
        name=Path(tmp.name)
    try:
        # Keep the pickle payload limited to tensors and JSON-compatible primitives.
        spec=json.loads(json.dumps(spec,default=lambda v:v.item() if hasattr(v,"item") else list(v)))
        torch.save({"spec":spec,"state_dict":model.state_dict()},name)
        name.replace(target)
    finally:
        if name.exists(): name.unlink()
    print(f"saved {target} ({target.stat().st_size} bytes, {spec['parameters']} parameters, {perf_counter()-start:.1f}s fitting)",flush=True)
    return model,spec


def load_checkpoint(path):
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    spec=checkpoint["spec"]
    if spec["format"]!=FORMAT or spec["classes"]!=[0,1,3]:
        raise ValueError("Unsupported checkpoint format or outcome order")
    tokenizer={"word_buckets":WORD_BUCKETS,"char_buckets":CHAR_BUCKETS,"max_query_tokens":Q_LEN,"max_title_tokens":T_LEN}
    if spec["tokenizer"]!=tokenizer:
        raise ValueError("Checkpoint tokenizer does not match this implementation")
    model=TinyRanker(len(spec["features"]))
    model.load_state_dict(checkpoint["state_dict"],strict=True)
    model.eval()
    return model,spec


def run_stage(stage, train_file, test_file, output, cache_dir, threads):
    started=perf_counter()
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    data=csv_data(train_file,cache_dir)
    if np.any(data.day<0):
        raise ValueError("The prescribed contest folds require a nonnegative day on every training row")
    if stage=="valid":
        fit_window=data.day<3
        target_rows=np.flatnonzero(data.day>=3)
        dest="tiny_valid.pt"
    elif stage=="early":
        fit_window=data.day<2
        target_rows=np.flatnonzero(data.day==2)
        dest="tiny_early.pt"
    else:
        fit_window=np.ones(len(data.day),dtype=bool)
        target_rows=None
        dest="tiny.pt"
    if not fit_window.any() or (target_rows is not None and not len(target_rows)):
        raise ValueError(f"No data for the requested {stage} window")
    model,spec=train_checkpoint(data,fit_window,output/dest,threads)
    # Real-test and validation scores are generated from the saved checkpoint.
    del model
    model,spec=load_checkpoint(output/dest)
    if stage=="test":
        del data
        data=csv_data(test_file,cache_dir)
    pred_start=perf_counter()
    probs=predict_proba(model,spec,data,target_rows)
    np.save(output/f"probs_{stage}.npy",probs)
    np.save(output/f"pred_{stage}.npy",expected_gain(probs))
    stats={**spec,"rows_scored":len(probs),"checkpoint_bytes":(output/dest).stat().st_size,
           "predict_seconds":perf_counter()-pred_start,"wall_seconds":perf_counter()-started}
    (output/f"stats_{stage}.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2))
    print(f"saved {len(probs)} {stage} forecasts, {stats['wall_seconds']:.1f}s overall",flush=True)


def write_forecasts(source, output, probabilities, probability_file=None, template=None):
    """Align score rows by their string key pair, preserving the requested template order."""
    keys=["search_id","item_id"]
    types={k:"string" for k in keys}
    items=pd.read_csv(source,usecols=keys,dtype=types,keep_default_na=False)[keys]
    if len(items)!=len(probabilities) or items.duplicated(keys).any() or items.eq("").any().any():
        raise ValueError("The input requires one unique nonempty search_id,item_id pair per prediction")
    if template:
        wanted=pd.read_csv(template,usecols=keys,dtype=types,keep_default_na=False)[keys]
        if len(wanted)!=len(items) or wanted.duplicated(keys).any():
            raise ValueError("Template length or uniqueness mismatch")
        if not wanted.equals(items):
            indices=pd.MultiIndex.from_frame(items).get_indexer(pd.MultiIndex.from_frame(wanted))
            if np.any(indices<0):
                raise ValueError("The template contains pairs absent from the source")
            probabilities=probabilities[indices]
        items=wanted
    output=Path(output)
    protected={Path(source).resolve()}
    if template: protected.add(Path(template).resolve())
    if output.resolve() in protected or (probability_file and Path(probability_file).resolve() in protected|{output.resolve()}):
        raise ValueError("Choose distinct input, submission and optional probability paths")
    output.parent.mkdir(parents=True,exist_ok=True)
    items.assign(score=expected_gain(probabilities)).to_csv(output,index=False,float_format="%.17g")
    if probability_file:
        path=Path(probability_file)
        path.parent.mkdir(parents=True,exist_ok=True)
        items.assign(p0=probabilities[:,0],p1=probabilities[:,1],p3=probabilities[:,2],
                     score=expected_gain(probabilities)).to_csv(path,index=False,float_format="%.17g")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="command",required=True)
    tr=cmd.add_parser("train",help="fit on all dates in a labeled raw contest CSV")
    tr.add_argument("--train",type=Path,required=True)
    tr.add_argument("--model",type=Path,required=True)
    tr.add_argument("--cache-dir",type=Path)
    tr.add_argument("--threads",type=int,choices=[1,2],default=2)
    pr=cmd.add_parser("predict",help="score every supplied candidate, preserving raw/test-template order")
    pr.add_argument("--data",type=Path,required=True)
    pr.add_argument("--model",type=Path,required=True)
    pr.add_argument("--output",type=Path,required=True)
    pr.add_argument("--template",type=Path)
    pr.add_argument("--probabilities-output",type=Path)
    pr.add_argument("--cache-dir",type=Path)
    pr.add_argument("--threads",type=int,choices=[1,2],default=1)
    pr.add_argument("--batch-size",type=int,default=4096)
    rr=cmd.add_parser("run",help="reproduce a prescribed contest time fold")
    rr.add_argument("--stage",choices=["valid","early","test"],required=True)
    rr.add_argument("--train",type=Path,required=True)
    rr.add_argument("--test",type=Path)
    rr.add_argument("--out",type=Path,required=True)
    rr.add_argument("--cache-dir",type=Path)
    rr.add_argument("--threads",type=int,choices=[1,2],default=2)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command=="train":
        if args.train.resolve()==args.model.resolve():
            raise ValueError("The checkpoint must be separate from the input CSV")
        data=csv_data(args.train,args.cache_dir)
        train_checkpoint(data,np.ones(len(data.y),dtype=bool),args.model,args.threads)
    elif args.command=="predict":
        paths=[args.output]+([args.probabilities_output] if args.probabilities_output else [])
        if any(path.resolve()==args.model.resolve() for path in paths):
            raise ValueError("Output files must be separate from the model checkpoint")
        model,spec=load_checkpoint(args.model)
        data=csv_data(args.data,args.cache_dir)
        p=predict_proba(model,spec,data,batch_size=args.batch_size)
        write_forecasts(args.data,args.output,p,args.probabilities_output,args.template)
        print(f"saved {len(p)} forecasts to {args.output}",flush=True)
    else:
        if args.stage=="test" and args.test is None:
            parser.error("--stage test requires --test")
        run_stage(args.stage,args.train,args.test,args.out,args.cache_dir,args.threads)


if __name__=="__main__":
    main()
