"""A matched V85 trunk should predict as before until the 18 extra features get weight."""
from v108.train import model_for,torch,tiny,extend,ROOT,OUT,write,np,SPEC
def main():
    torch.set_num_threads(1)
    data=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    d=extend(data,'train')
    torch.manual_seed(SPEC['seed'])
    ref=tiny.TinyRanker(len(data.names)).eval()
    torch.manual_seed(SPEC['seed'])
    net=model_for(len(d.names)).eval()
    ix=np.arange(4096)
    errs=[]
    with torch.no_grad():
        for y,z in zip(tiny.forward_rows(ref,data,ix),tiny.forward_rows(net,d,ix)):
            torch.testing.assert_close(y,z,atol=1e-6,rtol=0)
            errs.append(float((y-z).abs().max()))
    out=dict(checked_rows=len(ix),max_initial_delta=errs,parameters=sum(p.numel() for p in net.parameters()))
    write(OUT/'matched_initialization.json',out);print(out)
if __name__=='__main__':main()
