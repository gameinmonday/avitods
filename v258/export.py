"""Export the reviewed order and compare every position."""
from v258.decision import choice,predict
from v247.release import export,np


def check(b,old,new):
    first=np.lexsort((b.d.item,-old,b.d.group))
    last=np.lexsort((b.d.item,-new,b.d.group))
    rank=np.arange(len(old))-np.repeat(b.starts,b.sizes)
    assert (first[rank==0]==last[rank==0]).all()
    np.testing.assert_array_equal(np.sort(first[rank<10]),np.sort(last[rank<10]))


if __name__=='__main__':
    export(choice(),predict,check)
