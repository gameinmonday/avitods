"""Train V107 on the same queries as the V85 controlled experiment."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from v6 import tiny
from v6.tiny_train import _query_batches,_normalized_gains
from v19.bench import ROOT,write,digest
from evaluate import group_starts
from v107.model import SlateNet,forward_rows,predict
from v85.train import SPEC as SETTINGS
OUT=ROOT/'results_v107/slate'
SPEC={**SETTINGS, 'design':'Same V85 loss, data, underlying initial weights, rate, schedule and complete slate batches. Add an 80 to 16 to 2 network predicting changes in both logits from the 40 hidden values and 40 within-slate z values with a variance floor of .04. Last weights start at zero.',
      'primary':'Compare standalone p*h against V85, V86 and V6. Require gains on early, both late days and weighted late to consider rolling into the ensemble. Blend and cutoff checks compare against V102. Ensemble changes must independently pass the chronological gate.'}
def fit(data,mask):
    ix=np.flatnonzero(mask)
    starts=group_starts(data.group[ix]);n=np.diff(np.r_[starts,len(ix)])
    assert not np.isin(data.group[~mask],data.group[ix[starts]]).any()
    target=data.y[ix]
    gain,active=_normalized_gains(target,n)
    assert np.all((gain>=0)&(gain<=1)) and np.all((gain>0)==(target>0))
    engaged=(target>0).astype('float32')
    scale=float(engaged.mean())
    torch.manual_seed(SPEC['seed'])
    rng=np.random.default_rng(SPEC['seed']+1)
    model=SlateNet(len(data.names))
    # Creating the residual branch must not alter dropout streams.
    torch.manual_seed(SPEC["seed"])
    tiny.TinyRanker(len(data.names))
    with torch.no_grad():model.outputs.bias[1]=0.
    opt=torch.optim.AdamW(model.parameters(),lr=SPEC['lr'],weight_decay=.003)
    losses=[]
    for epoch in range(SPEC['epochs']):
        model.train();buf=[]
        for rr,order,counts in _query_batches(n,SPEC['batch'],rng):
            rows=ix[rr]
            p,h,aux=forward_rows(model,data,rows)
            y=torch.from_numpy(engaged[rr]);t=torch.from_numpy(gain[rr])
            nll=F.binary_cross_entropy_with_logits(p,y,reduction='sum')
            soft=(F.binary_cross_entropy_with_logits(h,t,reduction='none')*y).sum()
            nll=(nll+soft)/(len(rr)*scale)
            score=F.logsigmoid(p)+F.logsigmoid(h)
            g=torch.from_numpy(np.repeat(np.arange(len(counts)),counts))
            rank=tiny_train_list(score,t,g,len(counts),int(active[order].sum()))
            teach=torch.from_numpy(np.nan_to_num(data.x[rows,0].astype(np.float32)).clip(-6.,6.))
            hub=F.smooth_l1_loss(aux,teach)
            loss=nll+.55*rank+.18*hub
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
            buf.append([nll.item(),rank.item(),hub.item()])
        losses.append(np.mean(buf,axis=0).tolist())
        print(epoch+1,len(ix),len(n),losses[-1],flush=True)
    return model,dict(rows=len(ix),queries=len(n),epochs=losses,parameters=sum(p.numel() for p in model.parameters()))
from v6.tiny_train import _list_loss as tiny_train_list
def run(stages):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True,parents=True)
    recipe=dict(SPEC,sha256=digest(ROOT/'v107/train.py'),model_sha256=digest(ROOT/'v107/model.py'))
    if (OUT/'training.json').exists():
        assert recipe==json.loads((OUT/'training.json').read_text())
    else:write(OUT/'training.json',recipe)
    data=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    for stage in stages:
        if stage.startswith('half'):
            path=ROOT/f'results_all_days/work/day0_fold{stage[-1]}/split'
            allowed=np.zeros(len(data.day),bool)
            allowed[np.load(path/'train_rows.npy')]=True
            ix=np.load(path/'test_rows.npy')
            assert np.all(data.day[allowed]==0) and np.all(data.day[ix]==0)
        else:
            allowed=np.isin(data.day,SPEC['history'][stage])
            ix=np.flatnonzero(np.isin(data.day,[3,4] if stage=='late' else [int(stage[-1])]) if stage!='test' else ~allowed)
        assert not allowed[ix].any()
        model,info=fit(data,allowed)
        torch.save(model.state_dict(),OUT/f'{stage}.pt')
        if stage=='test':
            test=tiny.csv_data(ROOT/'data/test.csv.gz',None)
            pp=predict(model,test,np.arange(len(test.group)))
        else:pp=predict(model,data,ix)
        np.save(OUT/f'{stage}.npy',pp)
        write(OUT/f'{stage}.json',dict(stage=stage,**info,n_out=len(pp),checkpoint=digest(OUT/f'{stage}.pt')))
        print('saved',stage,len(pp),flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stages',nargs='+',choices=SPEC['history'])
    run(cli.parse_args().stages)
