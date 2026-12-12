"""Checked V248 scores for the same 183 history perturbations used by V233."""
from unittest.mock import patch
from v250.base import ROOT, OUT, CACHE, ANCHOR, write, digest, np, pd, json, PreparedNDCG, dataset
from v248.stack import archived, shifts, devices, read, changes
from v233 import masked as v
from v200.evaluate import CUTS, COUNT, scenarios, report, compact, observe


def prepare():
    for key in ['gap','d3','d4']:
        b,a,z=dataset(4 if key=='gap' else int(key[1]))
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=m.ideal>0
        small,ix=compact(b,ok)
        src=v.CACHE/f'{key}_views.npy'
        assert digest(src)==json.loads((v.OUT/f'{key}_views.json').read_text())['sha256']
        mat=np.load(src,mmap_mode='r')
        rows=read('gap' if key=='gap' else key[1])[ix]
        masks={}
        for cut in CUTS:
            x=a[ix,:11].copy()
            x[(x[:,8]>0)&(x[:,10]<cut),8]=0
            masks[cut]=changes(x,rows)['demand']
        penalty=shifts(b,a,devices(b))['penalty'][ix]
        metric=PreparedNDCG(small.d.group,small.d.item,b.d.y[ix])
        path=CACHE/f'{key}_views.npy'
        buf=np.lib.format.open_memmap(path,mode='w+',dtype='float64',shape=mat.shape)
        full=np.load(CACHE/(('gap' if key=='gap' else key[1])+'.npy'))[ix]
        values=[]
        for i,base in enumerate(mat):
            cut=CUTS[(i-1)%len(CUTS)] if i else 0
            buf[i]=archived(small,base,masks[cut])+penalty
            if i==0:
                np.testing.assert_array_equal(buf[0],full)
            values.append(metric.per_query(buf[i]))
        buf.flush()
        ref=pd.read_csv(ANCHOR.parent/f'checks/{key}_masks.csv')
        expect=ref[ref.model=='penalty'].sort_values('rep').ndcg.values
        _,got=scenarios(np.stack(values)[:,:,None])
        r=np.mean(got.reshape(COUNT,-1),axis=1)
        np.testing.assert_allclose(r,expect,atol=2.e-15,rtol=0.)
        write(OUT/f'{key}_views.json',dict(count=len(mat),rows=len(ix),sha256=digest(path),
                                             ndcg=float(r.mean())))
        print('checked',key,r.mean(),flush=True)


def evaluate(folder,names,factory,keys=('gap','d3','d4')):
    with patch.object(v,'OUT',OUT),patch.object(v,'CACHE',CACHE):
        v.evaluate(folder,names,factory,keys)
    for tag in [*keys, *(['late'] if 'd3' in keys and 'd4' in keys else [])]:
        for ext in ['','_masks']:
            path=folder.parent/'checks'/f'{tag}{ext}.csv'
            t=pd.read_csv(path,float_precision='round_trip').rename(columns={'v225':'v248'})
            t.to_csv(path,index=False)


if __name__=='__main__':
    prepare()
