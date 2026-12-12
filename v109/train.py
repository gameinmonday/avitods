"""Complete the controlled two-by-two trial of slate normalization and 18 behavioral inputs."""
import argparse,json
from unittest.mock import patch
from v107 import train as net
from v107.model import SlateNet,torch,predict,np
from v108.signals import extend,ROOT,write,digest
from v6 import tiny
from v6.tiny_features import _FEATURES
OUT=ROOT/'results_v109/combined'
SPEC=dict(seed=net.SPEC['seed'],history=net.SPEC['history'],primary='joint full model',
    design='Same V107 loss, initialization, dropout sequence, data, inference and shuffles. Expand the numerical coordinates, start new weights at zero as in V108. Complete the 2 x 2 design comparing V85, V107, V108 and V109. Compare full standalone normalized gains and run adoption checks on the best historical micro solution.',
    gate='Standalone gains do not license a release. An integrated change must beat V102 on early, day 3 including at least 3 folds, day 4, late, and pooled and reweighted late and pooled. Then require both strict shift checks.')
def expanded(count):
    old=len(_FEATURES)
    assert count==old+18
    with torch.random.fork_rng(devices=[]):
        model=SlateNet(count)
    ref=SlateNet(old).state_dict()
    with torch.no_grad():
        for key,val in model.state_dict().items():
            if key in ('shared.0.weight','direct.weight'):
                val.zero_();val[:,:old]=ref[key][:,:old]
                if key=='shared.0.weight':val[:,count:]=ref[key][:,old:]
            else:val.copy_(ref[key])
    return model
def run(stages):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    recipe={**SPEC,'sha256':{p:digest(ROOT/p) for p in ('v109/train.py','v107/train.py','v107/model.py','v108/signals.py')}}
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
        with patch.object(net,'SlateNet',expanded):
            model,info=net.fit(data,keep)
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
