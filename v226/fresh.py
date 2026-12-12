"""Recompute the original competition inputs without reusing any arrays and compare hashes."""
from v45.reproduce import stage_sources,link,component_paths,production,sha,NAVEC_SHA,NAMES
from pathlib import Path
import tempfile,sys,os,subprocess,json,time
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v226/checks'
def run(src,dst,prior,asset):
    assert not dst.exists()
    dst.mkdir(mode=0o700,parents=True)
    stage_sources(src,dst)
    for name in NAMES:
        origin=prior/'data'/name
        link(origin if origin.exists() else src/'data'/name,dst/'data'/name)
    assert sha(asset)==NAVEC_SHA
    link(asset,dst/'v2/models/navec_hudlit.tar')
    env=os.environ.copy()
    env['PYTHONPATH']=str(dst)
    env.update({k:'1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS')})
    for cmd in production(False):
        print('start',cmd,flush=True)
        tic=time.perf_counter()
        subprocess.run([sys.executable,'-u',*cmd],cwd=dst,env=env,check=True)
        print('done',cmd,round(time.perf_counter()-tic,2),flush=True)
    compare(src,dst,prior)
def compare(src,dst,prior):
    hashes={}
    for path in component_paths(src):
        new=sha(dst/path)
        hashes[str(path)]=dict(sha256=new,identical=new==sha(prior/path))
        print(path,hashes[str(path)]['identical'],flush=True)
    result=dict(mode='fresh V3 training, published V6 checkpoint, V9 text, no cached arrays',inputs=hashes,
                assets=dict(navec=NAVEC_SHA),commands=production(False),all_matched=all(x['identical'] for x in hashes.values()))
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'fresh.json').write_text(json.dumps(result,indent=2)+'\n')
    assert result['all_matched']
if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:]))
