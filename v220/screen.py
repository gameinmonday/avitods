"""D0–2 diagnostic only. Residuals are relative to the frozen V209."""
from v220.boundaries import values,OUT
from v194.common import analyze
from v210.against import current
from unittest.mock import patch
def study(r,b,a):
    for k,v in values(b,a).items():r.add(k,v)
if __name__=='__main__':
    with patch('v194.common.current',side_effect=lambda b,a,z:(current(b,a,z),)):
        analyze(OUT,study)
