"""Stage only implementation files, fixed recipes, the small D0 models, and the two isolated dates."""
import argparse
from pathlib import Path
import os,shutil,subprocess,sys
from v19.bench import ROOT
def link(src,dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    if dst.is_symlink() and dst.resolve()==src.resolve():return
    dst.symlink_to(src.resolve(strict=True))
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--directory',type=Path,required=True)
    cli.add_argument('--prepare',action='store_true')
    cli.add_argument('--routing',action='store_true')
    args=cli.parse_args()
    work,dst=args.work.resolve(),args.directory.resolve()
    if dst==ROOT or dst==work:raise ValueError('Use a separate output directory')
    dst.mkdir(parents=True,exist_ok=True)
    mark=dst/'.isolated98'
    if not mark.exists():
        if any(dst.iterdir()):raise ValueError('Use a new directory')
        mark.write_text(str(work))
    assert mark.read_text()==str(work)
    for src in [ROOT,*[p for p in ROOT.glob('v[0-9]*') if p.is_dir() and p.name[1:].isdigit()]]:
        target=dst/src.relative_to(ROOT);target.mkdir(exist_ok=True)
        for pattern in ('*.py','*.cpp','*.h','*recipe.json','*spec.json'):
            for p in src.glob(pattern):shutil.copyfile(p,target/p.name)
    for name in ['data','cache','v2/cache','v2/frozen','v3/reference','gap_networks']:
        if (work/name).is_dir():link(work/name,dst/name)
    env=os.environ.copy();env['PYTHONPATH']=str(dst)
    if args.prepare:
        subprocess.run([sys.executable,'-u','v9/text_features.py','test'],cwd=dst,env=env,check=True)
        subprocess.run([sys.executable,'-u','-m','v98.forecast','prepare'],cwd=dst,env=env,check=True)
        return
    for name in ('v2','v3'):
        for p in (work/name).rglob('*.npy'):
            if 'cache' in p.parts:continue
            link(p,dst/p.relative_to(work))
    link(work/'gap_networks/20262.npy',dst/'v6/tiny/probs_test.npy')
    for name in ['v22/neural/through_day0.pt','v23/contrast/day2.json']:
        src=ROOT/('results_'+name)
        if not src.exists():
            v,ref=name.split('/',1)
            src=ROOT/v/'reference'/ref
        link(src,dst/('results_'+name))
    subprocess.run([sys.executable,'-u','-m','v98.forecast','route' if args.routing else 'predict'],cwd=dst,env=env,check=True)
if __name__=='__main__':main()
