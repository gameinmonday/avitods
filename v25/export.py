"""Apply the 129-parameter correction from the archive and verify the official V25 submission."""
import numpy as np
from v19.bench import ROOT,digest
from v20.export import export,OPTIONS,verify_formula
from v22.export import prepare
from v22.neural_strength import torch, Strength, read, predict,HASH,OUT
from v25.micro import candidate

def restore():
    prepare()
    verify_formula('v25','micro')
    path=OUT/'production.pt'
    if not path.is_file():path=ROOT/'v22/reference/neural/production.pt'
    pack=torch.load(path,map_location='cpu',weights_only=True)
    assert pack['recipe']==HASH and pack['last_fit_day']==4
    model=Strength(pack['width'])
    model.load_state_dict(pack['weights'])
    d=read('test')
    pred,_=predict(d,model.eval())
    OUT.mkdir(parents=True,exist_ok=True)
    existing=OUT/'pred_test.npy'
    if existing.exists(): np.testing.assert_array_equal(pred,np.load(existing))
    else: np.save(existing,pred)
    OPTIONS['micro']=(candidate,'v25','micro','micro')
if __name__=='__main__':
    restore()
    export(['micro'])
