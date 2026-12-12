"""Sanity tests of query membership, pointwise initialization and order invariance."""
from v107.model import SlateNet,forward_rows,predict,np,torch,TinyRanker
from v6 import tiny
from v19.bench import ROOT,write
from v107.train import OUT,SPEC
def main():
    torch.set_num_threads(1)
    d=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    torch.manual_seed(SPEC['seed']);a=SlateNet(len(d.names)).eval()
    torch.manual_seed(SPEC['seed']);b=TinyRanker(len(d.names)).eval()
    x=np.flatnonzero(d.group<53)
    m=np.flatnonzero(d.group==0)
    with torch.no_grad():
        for p,q in zip(forward_rows(a,d,x),tiny.forward_rows(b,d,x)):
            torch.testing.assert_close(p,q,atol=0,rtol=0)
        a.adjust[-1].weight.normal_(0,.2)
    p=predict(a,d,x)
    q=predict(a,d,x,limit=64)
    y=predict(a,d,m,limit=2)
    np.testing.assert_allclose(p,q,atol=5e-7,rtol=0)
    np.testing.assert_allclose(y,p[:len(m)],atol=5e-7,rtol=0)
    ix=np.arange(len(x))[::-1].copy()
    inv=predict(a,d,x[ix])[ix]
    np.testing.assert_allclose(p,inv,atol=5e-7,rtol=0)
    try:predict(a,d,x[1:])
    except AssertionError:pass
    else:raise AssertionError('Partial query not rejected')
    out=dict(initialized_like_v85=True,query_count=53,checked_batches=[2,64,4096],first_query_max_delta=float(abs(y-p[:len(m)]).max()),
       max_batch_delta=float(abs(p-q).max()),max_reverse_delta=float(abs(p-inv).max()),
       partial_query_rejected=True,parameters=sum(p.numel() for p in a.parameters()))
    write(OUT/'tests.json',out);print(out)
if __name__=='__main__':main()
