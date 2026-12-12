"""Build and verify a packed V109 challenger."""
from v109.decision import choice,score,OUT,filehash,json,write
from v102.export import restore as restore102
from v20.export import OPTIONS,export,verify_formula
def main():
    restore102()
    assert json.loads(verify_formula('v109','decision').read_text())==choice()
    OPTIONS['veto']=(score,'v109','decision','veto')
    export(['veto'])
    dest=OUT/'veto';path=dest/'export.json'
    data=json.loads(path.read_text())
    data.update(source='V102 with veto by V109, selected from 3 variants.',score_vector_sha256=filehash(dest/'scores.npy'),
                vs_v102=json.loads((OUT/'vs_v102.json').read_text()))
    assert data['packed_sha256']==filehash(dest/'submission-top10.txt')
    write(path,data)
    print(data['packed_sha256'],data['vs_v102'])
if __name__=='__main__':main()
