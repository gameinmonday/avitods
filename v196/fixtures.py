"""Cross-check leave-one-out competitor aggregation and protected ranks on toy slates."""
from types import SimpleNamespace as NS
from v196.history import side,np
from v196.interior import edit
from v196.scarcity import changes

def fixture():
    prices=np.array([50,80,100,200,300,90,120,130,140,110,100,100,50,80,150,170])
    size=np.array([12,4])
    b=NS(starts=np.array([0,12]),sizes=size,d=NS(group=np.repeat([0,1],size),item=np.arange(16)[::-1]))
    a=np.zeros((len(prices),14))
    a[:,0]=np.linspace(.1,.4,len(a))
    a[:,1]=prices
    a[:,9]=8
    a[:,12]=6
    a[:,13]=100
    a[0,8]=2
    d=side(b,a)
    np.testing.assert_array_equal(d['pos'],np.arange(1,16))
    for k,i in enumerate(d['pos']):
        others=(b.d.group==b.d.group[i])&(a[:,8]==0)
        others[i]=False
        signs=np.sign(100-a[others,1])
        np.testing.assert_allclose(d['bias'][k],signs.mean(),atol=1.e-14)
        np.testing.assert_allclose(d['weighted'][k],np.average(signs,weights=a[others,0]),atol=1.e-14)
        a2=a.copy();a2[i,0]=.9
        np.testing.assert_allclose(changes(b,a2)['combined'][i],changes(b,a)['combined'][i],atol=1.e-14)
    base=np.arange(16)*-.001
    for v in edit(b,base,changes(b,a)).values():
        np.testing.assert_array_equal(np.argsort(-v[:12])[:3],np.arange(3))
        np.testing.assert_array_equal(np.argsort(-v[:12])[10:],np.arange(10,12))
        np.testing.assert_array_equal(np.argsort(-v[12:]),np.arange(4))
    a[0,8]=5
    assert np.all(side(b,a)['pos']>=12)

if __name__=='__main__':fixture()
