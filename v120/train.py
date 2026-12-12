"""Distil an equal mixture of seven cross-fitted pre-stack experts into the V109 network."""
import argparse,json,shutil
from v109.train import expanded,ROOT,write,digest,torch,np,predict,extend,tiny,OUT as CONTROL
from v107.train import group_starts,_normalized_gains,_query_batches,tiny_train_list,forward_rows,F,SETTINGS
from v8.data import load_split
from evaluate import standardize_by_query
OUT=ROOT/'results_v120/student'
SPEC={**SETTINGS,'design':'Add a listwise teacher cross entropy, weight 0.85, to V109. One probability distribution over a complete search from 7 standardized earlier expert scores with equal weights and inverse temperature .65. No hard16 or tuned stack weights used. Use all training searches including inactive. At inference use only the trained network. Fixed V109 predictions on day 0 as the opposite half would see labels indirectly through distillation.',
      'primary':'Standalone, veto, and controls agreeing with V109 or adding a 1% student in place of original micro with frozen V109 veto. D0 fixed. D1-2, D3 (>=3 folds), D4, total and late both raw and weighted must improve. Stress required.'}
def teacher(data,mask):
    dest=np.full(len(mask),np.nan,np.float32)
    checks=[]
    for day in np.unique(data.day[mask]):
        d=load_split(int(day),labels=False)
        np.testing.assert_array_equal(d.rows,np.flatnonzero(mask&(data.day==day)))
        np.testing.assert_array_equal(d.group,data.group[d.rows])
        assert d.y is None
        raw=standardize_by_query(d.group,d.z[:,:7].mean(1))
        starts=group_starts(d.group);n=np.diff(np.r_[starts,len(raw)])
        x=np.exp(.65*(raw-np.repeat(np.maximum.reduceat(raw,starts),n)))
        dest[d.rows]=x/np.repeat(np.add.reduceat(x,starts),n)
        np.testing.assert_allclose(np.add.reduceat(dest[d.rows],starts),1.,rtol=5e-7)
        checks.append(dict(day=int(day),n=len(n),rows=len(raw),mean_top=float(np.maximum.reduceat(dest[d.rows],starts).mean())))
        del d
    assert np.isfinite(dest[mask]).all() and np.isnan(dest[~mask]).all()
    return dest,checks
def fit(data,mask):
    soft_target,checks=teacher(data,mask)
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
    model=expanded(len(data.names))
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
            distill=tiny_train_list(score,torch.from_numpy(soft_target[rows]),g,len(counts),len(counts))
            loss=nll+.55*rank+.18*hub+.85*distill
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
            buf.append([nll.item(),rank.item(),hub.item(),distill.item()])
        losses.append(np.mean(buf,axis=0).tolist())
        print(epoch+1,len(ix),len(n),losses[-1],flush=True)
    return model,dict(teacher=checks,rows=len(ix),queries=len(n),epochs=losses,parameters=sum(p.numel() for p in model.parameters()))
def run(stages):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True,parents=True)
    recipe={**SPEC,'sha256':{p:digest(ROOT/p) for p in ('v120/train.py','v109/train.py','v107/model.py','v108/signals.py','v8/data.py')}}
    if (OUT/'training.json').exists():assert json.loads((OUT/'training.json').read_text())==recipe
    else:write(OUT/'training.json',recipe)
    for i in (0,1):
        shutil.copyfile(CONTROL/f'half{i}.npy',OUT/f'half{i}.npy')
    data=extend(tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache'),'train')
    for stage in stages:
        keep=np.isin(data.day,SPEC['history'][stage])
        model,info=fit(data,keep)
        torch.save(model.state_dict(),OUT/f'{stage}.pt')
        if stage=='test':
            test=extend(tiny.csv_data(ROOT/'data/test.csv.gz',None),'test')
            pp=predict(model,test,np.arange(len(test.group)))
        else:
            ix=np.flatnonzero(np.isin(data.day,[3,4] if stage=='late' else [int(stage[-1])]))
            assert not keep[ix].any()
            pp=predict(model,data,ix)
        np.save(OUT/f'{stage}.npy',pp)
        write(OUT/f'{stage}.json',dict(stage=stage,**info,n_out=len(pp),checkpoint=digest(OUT/f'{stage}.pt')))
        print('saved',stage,len(pp),flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stages',nargs='+',choices=['day1','day2','late','test'])
    run(cli.parse_args().stages)
