"""Pack the V267 submission with invariants on all unaffected positions."""
from v267.decision import choice,predict
from v247.release import export,np


def check(b,old,new):
    first=np.lexsort((b.d.item,-old,b.d.group))
    last=np.lexsort((b.d.item,-new,b.d.group))
    rank=np.arange(len(old))-np.repeat(b.starts,b.sizes)
    fixed=(rank<3)|(rank>=10)
    np.testing.assert_array_equal(first[fixed],last[fixed])
    np.testing.assert_array_equal(old[first],new[last])


if __name__=='__main__':
    export(choice(),predict,check)
