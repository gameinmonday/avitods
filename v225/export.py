"""Export V225, validate all earlier release recipes, and verify packed positions."""
import argparse
from v150.decision import choice as intent
from v161.decision import choice as vintage
from v171.decision import choice as affinity
from v178.decision import choice as vote
from v183.decision import choice as matching
from v201.decision import choice as sequence
from v209.decision import choice as catalog
from v222.decision import choice as ensemble
from v225.decision import KEY,choice,score,reuse,OUT,filehash,json,write
from v118.decision import choice as before
from v142.decision import choice as last
from v146.decision import choice as penultimate
from v109.decision import choice as original
from v102.export import restore
from v20.export import OPTIONS,export,verify_formula

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--reuse-v222',action='store_true',help='Use saved V222 continuous scores only if they match the frozen SHA-256.')
    args=cli.parse_args()
    restore()
    for version,recipe in [('v109',original),('v118',before),('v142',last),('v146',penultimate),('v150',intent),('v161',vintage),('v171',affinity),('v178',vote),('v183',matching),('v201',sequence),('v209',catalog),('v222',ensemble),('v225',choice)]:
        assert json.loads(verify_formula(version,'decision').read_text())==recipe()
    OPTIONS[KEY]=(reuse if args.reuse_v222 else score,'v225','decision',KEY)
    export([KEY])
    dest=OUT/KEY
    path=dest/'export.json'
    data=json.loads(path.read_text())
    data.update(source='V222 with a price-per-gigabyte bonus for competitively priced storage.',
                score_vector_sha256=filehash(dest/'scores.npy'),vs_v222=json.loads((OUT/'vs_v222.json').read_text()))
    for name,key in [('submission-top10.txt','packed_sha256'),('submission.csv','csv_sha256'),('submission.csv.gz','csv_gz_sha256')]:
        assert data[key]==filehash(dest/name)
    write(path,data)
    print(data['packed_sha256'],data['vs_v222'])

if __name__=='__main__':main()
