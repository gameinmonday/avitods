"""Freeze a full OOF coefficient vector for the exploratory V24 challenger, or apply it test-only."""
import argparse
import numpy as np,json
from v24.transport import BASE,estimated,make,pred,row_weights,pairs,reference,ROOT,Boundary,OUT,write
from v20.export import OPTIONS,export,verify_formula
from v22.export import prepare

def training():
    ref=reference();history=[]
    for day in BASE['schedule']['test']:
        b=Boundary(day,labels=True)
        v,x,cols=make(b)
        z,t,w=pairs(b,v,x)
        ratio=row_weights(b,v,ref)
        history.append((z,t,w*ratio/np.average(ratio,weights=w)))
        print(day,len(w),flush=True)
        del b,x
    beta=estimated(history)['tilted']
    write(OUT/'full.json',dict(zip(['gap',*cols],beta.tolist())))

def model():
    path=OUT/'full.json'
    if not path.exists():path=ROOT/'v24/reference/transport/full.json'
    return json.loads(path.read_text())

def predict(b,base):
    coef=model()
    v,x,cols=make(b)
    assert list(coef)==['gap',*cols]
    beta=np.asarray(list(coef.values()))
    return dict(tilted=pred(v,x,beta))

def restore():
    prepare()
    verify_formula('v23','contrast')
    verify_formula('v24','transport')
    OPTIONS['tilted']=(predict,'v24','transport','tilted')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit',action='store_true')
    args=parser.parse_args()
    if args.fit:training()
    restore()
    export(['tilted'])
