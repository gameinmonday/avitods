"""Replicate V109 with the random stream of V85/107/108, no other changes."""
import argparse
from types import SimpleNamespace
from unittest.mock import patch
from v109 import train as release
from v109.train import ROOT,net,tiny,torch,_FEATURES,digest
OUT=ROOT/'results_v113/aligned'
WIDTH=len(_FEATURES)
STAGES=('half0','half1','day1','day2','late')
SPEC={**release.SPEC,
      'history':{k:release.SPEC['history'][k] for k in STAGES},
      'primary':'aligned V109, paired comparison against original V109 and V102',
      'design':'Keep V109 initialization and every learned parameter at width 73. Only the dummy V6 model used after reseeding to recreate the dropout stream has width 55, exactly matching V107 and V85. No training on test or scored rows.',
      'gate':'Report both standalone and exchange-veto effects on all 5 original dates. Require positive early and late, D3 including three parts, D4, raw/weighted total and late vs V109 before considering any further release checks.'}

def restore_stream(count):
    # This is the discarded dummy model inside net.fit, never the actual net.
    assert count==WIDTH+18
    return tiny.TinyRanker(WIDTH)

def run(stages):
    assert set(stages)<=set(STAGES) and WIDTH==55
    spec={**SPEC,'rng_sha256':digest(ROOT/'v113/train.py')}
    with patch.object(release,'OUT',OUT),patch.object(release,'SPEC',spec),patch.object(net,'tiny',SimpleNamespace(TinyRanker=restore_stream)):
        release.run(stages)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stages',nargs='+',choices=STAGES)
    run(cli.parse_args().stages)
