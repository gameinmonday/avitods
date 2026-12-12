"""Produce and decode the final V146 top ten. Earlier scores are always hash-checked."""
import argparse
from v146.decision import choice,score,reuse,OUT,filehash,json,write
from v118.decision import choice as before
from v142.decision import choice as last
from v109.decision import choice as original
from v102.export import restore
from v20.export import OPTIONS,export,verify_formula
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--reuse-v142',action='store_true',help='Use V142 row scores only if they match the frozen hash.')
    args=cli.parse_args()
    restore()
    for version,recipe in [('v109',original),('v118',before),('v142',last),('v146',choice)]:
        assert json.loads(verify_formula(version,'decision').read_text())==recipe()
    key='separate'
    OPTIONS[key]=(reuse if args.reuse_v142 else score,'v146','decision',key)
    export([key])
    dest=OUT/key;path=dest/'export.json'
    data=json.loads(path.read_text())
    data.update(source='V142 with bounded softmax coefficients from five historical days for purpose and other prepositions.',score_vector_sha256=filehash(dest/'scores.npy'),
                vs_v142=json.loads((OUT/'vs_v142.json').read_text()))
    assert data['packed_sha256']==filehash(dest/'submission-top10.txt')
    write(path,data)
    print(data['packed_sha256'],data['vs_v142'])
if __name__=='__main__':main()
