"""Tiny conditional IDCG model. The response after engagement is a fraction in [0,1]."""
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
from v108.signals import OUT,extend
from v85.train import SPEC as PLAN
from v6.tiny_features import _FEATURES
SPEC={**PLAN,'design':'Expand 55 inputs of V85 with 18 pre-show and context features from V108. Zero initial weights on new coordinates; all original V85 weights, data, optimizer and dropout stream matched. No labels from other rows in features. Within day 0 cross-fit, remove other half from repeat histories.',
 'primary':'Standalone score p*h vs V85. Also test paired differences of the two tiny networks, their agreement at the cutoff and raw replacement of the one percent contribution vs V102. Require positive early, D3 with at least 3 folds, D4, late and all, reweighted late and all; perform shift checks before a release.'}
def model_for(count):
    old=len(_FEATURES)
    assert count-old==18
    with torch.random.fork_rng(devices=[]):
        model=tiny.TinyRanker(count)
    ref=tiny.TinyRanker(old)
    src=ref.state_dict()
    with torch.no_grad():
        for key,val in model.state_dict().items():
            if key in ('shared.0.weight','direct.weight'):
                val.zero_()
                val[:,:old]=src[key][:,:old]
                if key=='shared.0.weight':val[:,count:]=src[key][:,old:]
            else:val.copy_(src[key])
    return model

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
    model=model_for(len(data.names))
    with torch.no_grad():model.outputs.bias[1]=0.
    opt=torch.optim.AdamW(model.parameters(),lr=SPEC['lr'],weight_decay=.003)
    losses=[]
    for epoch in range(SPEC['epochs']):
        model.train();buf=[]
        for rr,order,counts in _query_batches(n,SPEC['batch'],rng):
            rows=ix[rr]
            p,h,aux=tiny.forward_rows(model,data,rows)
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
def predict(model,data,ix):
    model.eval()
    preds=np.empty((len(ix),2),np.float32)
    with torch.no_grad():
        for i in range(0,len(ix),4096):
            r=ix[i:i+4096]
            p,h,_=tiny.forward_rows(model,data,r)
            preds[i:i+len(r)]=torch.stack((p.sigmoid(),h.sigmoid()),1).numpy()
    assert np.all(np.isfinite(preds)) and preds.min()>0 and preds.max()<=1
    return preds
def run(stages):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True,parents=True)
    recipe=dict(SPEC,sha256=digest(ROOT/'v108/train.py'),inputs=digest(ROOT/'v108/signals.py'))
    if (OUT/'training.json').exists():
        assert recipe==json.loads((OUT/'training.json').read_text())
    else:write(OUT/'training.json',recipe)
    raw=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    part=None
    for stage in stages:
        mode='half' if stage.startswith('half') else 'train'
        if mode!=part:
            data=extend(raw,mode)
            part=mode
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
            test=extend(tiny.csv_data(ROOT/'data/test.csv.gz',None),'test')
            pp=predict(model,test,np.arange(len(test.group)))
        else:pp=predict(model,data,ix)
        np.save(OUT/f'{stage}.npy',pp)
        write(OUT/f'{stage}.json',dict(stage=stage,**info,n_out=len(pp),checkpoint=digest(OUT/f'{stage}.pt')))
        print('saved',stage,len(pp),flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stages',nargs='+',choices=SPEC['history'])
    run(cli.parse_args().stages)
