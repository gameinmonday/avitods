"""Generate an offline, searchable five-day comparison from the published aggregates."""
from v273.compare import ROOT,pd,ROWS
from pathlib import Path
import json
FOLDER=ROOT/'results_v273'

def build():
    t=pd.read_csv(FOLDER/'comparison.csv',sep=';',decimal=',',encoding='utf-8-sig')
    t=t[['Раунд','Кандидат',*[f'День {j}' for j in range(5)],'Итого дни 0–4','Итого дни 3–4']]
    assert not t.isna().any().any()
    data=t.values.tolist()
    wanted=['V3','99/1','V183/families/expensive','V201/sequence/follow','V209/combined/joint','V219/graph/joint','V222/vote/six','V223/measures/memory','V225/stack/memory','V225/stack/union','V228/rescue/inside','V229/families/tree','V229/families/net','V229/families/blend','V229/families/pctr','V229/families/tiny',
            'V235/roles/penalty','V238/slate/posterior','V240/order/demand','V245/ablation/stop',
            'V248/stack/penalty','V248/stack/minority','V251/stack/double','V254/stability/random','V258/entry/review',
            'V261/attend/separate','V261/attend/votes','V263/stack/allow','V265/families/xgb',
            'V265/families/cat','V265/families/lgb','V265/families/trees','V265/families/network',
            'V265/families/equal','V267/team/open']
    labels={f'V{v}/{path}':label for v,path,label in ROWS}
    indices=[0,1]
    for key in wanted[2:]:
        idx=t.index[(t['Раунд']==key.split('/')[0])&(t['Кандидат']==labels[key])]
        assert len(idx)==1,key
        indices.append(int(idx[0]))
    info=dict(data=data,chosen=indices,short=['V3','99/1','V183','V201','V209','V219','V222','V223 · ГБ','V225 · ГБ','V225 · все единицы','V228 · десятка','ML','DL','ML + DL','pCTR','V6','V235','V238','V240','V245 · DL','V248','V248 · pCTR','V251','V254','V258','V261 · DL','V261','V263','XGBoost','CatBoost','LightGBM','Три бустинга','Внимание','Бустинги + DL','V267'])
    template=(ROOT/'v273/explore.html').read_text()
    final=template.replace('/*TABLE*/',json.dumps(info,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c'))
    (FOLDER/'compare.html').write_text(final)
    print(len(data),len(final),indices)
if __name__=='__main__':build()
