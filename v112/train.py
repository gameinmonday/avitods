"""Match V109 but model conditional contributions of contacts and noncontact opens separately."""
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
from v112.model import FactorNet,forward_rows,predict
from v108.signals import extend
from v85.train import SPEC as SETTINGS
OUT=ROOT/'results_v112/factor'
SPEC={**SETTINGS,'design':'Four logits p=P(action), c=P(contact|action), h1=E[1/IDCG|open only], h3=E[3/IDCG|contact]. Maximize full-slate expected gain using p*((1-c)*h1+c*h3). The contact classifier is trained on actions only. Full conditional BCE weight .75, no oversampling. Same otherwise as V109.',
      'primary':'Compare utility to V109 standalone, and use this utility at the V109 veto point. Controls protect conditional contact contribution or use average utility with V109. Require positive total, early, late, each late date, weighted total and late, D3 >=3 parts vs V109. Inspect contacts separately.'}
def fit(data,mask):
    ix=np.flatnonzero(mask)
    starts=group_starts(data.group[ix]);n=np.diff(np.r_[starts,len(ix)])
    assert not np.isin(data.group[~mask],data.group[ix[starts]]).any()
    target=data.y[ix]
    gain,active=_normalized_gains(target,n)
    assert np.all((gain>=0)&(gain<=1)) and np.all((gain>0)==(target>0))
    engaged=(target>0).astype('float32')
    scale=float(engaged.mean())
    rng=np.random.default_rng(SPEC['seed']+1)
    torch.manual_seed(SPEC["seed"])
    state=torch.random.get_rng_state()
    model=FactorNet(len(data.names))
    torch.random.set_rng_state(state)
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
            p,h1,c,h3,aux=forward_rows(model,data,rows)
            y=torch.from_numpy(engaged[rr]);t=torch.from_numpy(gain[rr])
            nll=F.binary_cross_entropy_with_logits(p,y,reduction='sum')
            contact=torch.from_numpy((target[rr]==3).astype('float32'))
            response=torch.where(contact>0,h3,h1)
            soft=(F.binary_cross_entropy_with_logits(response,t,reduction='none')*y).sum()
            soft+=.75*(F.binary_cross_entropy_with_logits(c,contact,reduction='none')*y).sum()
            nll=(nll+soft)/(len(rr)*scale)
            score=F.logsigmoid(p)+torch.logaddexp(F.logsigmoid(-c)+F.logsigmoid(h1),F.logsigmoid(c)+F.logsigmoid(h3))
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
    recipe={**SPEC,'sha256':{p:digest(ROOT/p) for p in ('v112/train.py','v112/model.py','v109/train.py','v107/model.py','v108/signals.py')}}
    if (OUT/'training.json').exists():assert json.loads((OUT/'training.json').read_text())==recipe
    else:write(OUT/'training.json',recipe)
    raw=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    part=None
    for stage in stages:
        mode='half' if stage.startswith('half') else 'train'
        if mode!=part:data=extend(raw,mode);part=mode
        if mode=='half':
            path=ROOT/f'results_all_days/work/day0_fold{stage[-1]}/split'
            keep=np.zeros(len(data.day),bool)
            keep[np.load(path/'train_rows.npy')]=True
            ix=np.load(path/'test_rows.npy')
            assert np.all(data.day[keep]==0) and np.all(data.day[ix]==0)
        else:
            keep=np.isin(data.day,SPEC['history'][stage])
            ix=np.flatnonzero(np.isin(data.day,[3,4] if stage=='late' else [int(stage[-1])]) if stage!='test' else ~keep)
        assert not keep[ix].any()
        model,info=fit(data,keep)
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
