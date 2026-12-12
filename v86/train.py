"""Matched control for V85. Restore the conditional contact objective while keeping the same initialization, examples, optimiser and seed."""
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
OUT=ROOT/'results_v86/contact'
SPEC={'seed':85011,'batch':4096,'epochs':3,'lr':.0012,'design':'V85 with the conditional contact loss and the expected linear gain score of V6. Same training rows, dropout, initialization (including zero bias for head 2), AdamW, epochs, batch order and no post-training calibration.',
      'history':{'half0':[0],'half1':[0],'day1':[0],'day2':[0,1],'late':[0,1,2],'test':[0,1,2,3,4]},
      'primary':'Disallow V67 swaps if the new network disagrees, otherwise keep V81. Controls use it alone as the last needed cut-off vote instead of two V67 heads, and add one percent of its log expected normalized gains before V12 in place of V6. Compare with V81 on all days, D3 >=3 folds, D4, early, weighted overall/late.'}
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
    model=tiny.TinyRanker(len(data.names))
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
            contact=torch.from_numpy((target[rr]==3).astype('float32'))
            soft=(F.binary_cross_entropy_with_logits(h,contact,reduction='none')*y).sum()
            nll=(nll+soft)/(len(rr)*scale)
            score=F.logsigmoid(p)+torch.log1p(2.*h.sigmoid())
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
    recipe=dict(SPEC,sha256=digest(ROOT/'v86/train.py'))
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
