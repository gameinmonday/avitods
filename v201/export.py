"""Produce and decode the final V201 top ten. Earlier scores are always hash-checked."""
import argparse
from v150.decision import choice as intent
from v161.decision import choice as vintage
from v171.decision import choice as affinity
from v178.decision import choice as vote
from v183.decision import choice as matching
from v201.decision import KEY,choice,score,reuse,OUT,filehash,json,write
from v118.decision import choice as before
from v142.decision import choice as last
from v146.decision import choice as penultimate
from v109.decision import choice as original
from v102.export import restore
from v20.export import OPTIONS,export,verify_formula
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--reuse-v183',action='store_true',help='Use V171, V178 and V183 row scores only if they match the frozen hash.')
    args=cli.parse_args()
    restore()
    for version,recipe in [('v109',original),('v118',before),('v142',last),('v146',penultimate),('v150',intent),('v161',vintage),('v171',affinity),('v178',vote),('v183',matching),('v201',choice)]:
        assert json.loads(verify_formula(version,'decision').read_text())==recipe()
    key=KEY
    OPTIONS[key]=(reuse if args.reuse_v183 else score,'v201','decision',key)
    export([key])
    dest=OUT/key;path=dest/'export.json'
    data=json.loads(path.read_text())
    data.update(source='V183 plus V194 following, with its top ten internally reordered as in V198.',score_vector_sha256=filehash(dest/'scores.npy'),
                vs_v183=json.loads((OUT/'vs_v183.json').read_text()))
    assert data['packed_sha256']==filehash(dest/'submission-top10.txt')
    write(path,data)
    print(data['packed_sha256'],data['vs_v183'])
if __name__=='__main__':main()
