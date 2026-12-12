"""Package the V118 candidate and verify all positions with the organizer's format."""
from v118.decision import choice,score,OUT,filehash,json,write
from v109.decision import choice as before
from v102.export import restore
from v20.export import OPTIONS,export,verify_formula
def main():
    restore()
    assert json.loads(verify_formula('v109','decision').read_text())==before()
    assert json.loads(verify_formula('v118','decision').read_text())==choice()
    key='intermittent'
    OPTIONS[key]=(score,'v118','decision',key)
    export([key])
    dest=OUT/key;path=dest/'export.json'
    data=json.loads(path.read_text())
    data.update(source='V109 with V118 intermittent exposure correction, selected from 3 variants.',score_vector_sha256=filehash(dest/'scores.npy'),
                vs_v109=json.loads((OUT/'vs_v109.json').read_text()))
    assert data['packed_sha256']==filehash(dest/'submission-top10.txt')
    write(path,data)
    print(data['packed_sha256'],data['vs_v109'])
if __name__=='__main__':main()
