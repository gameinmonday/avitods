"""Readable D0-D4 interval report from the strict embargo and stress runs."""
from v19.bench import ROOT
import pandas as pd
def main():
    src=pd.read_csv(ROOT/'results_v98/gap/scores_routed.csv')
    stress=pd.read_csv(ROOT/'results_v99/paired.csv')
    alt=pd.read_csv(ROOT/'results_v102/gap/paired.csv')
    rows=[]
    repl={'routed_81':'V81','routed_67':'V67','blend99':'99/1','different':'V102','routed_59':'V59','routed_79':'V79','routed_45':'V45'}
    def emit(mode,name,ref,n,x,d,lo,hi):
        rows.append({'История':mode,'Вариант':repl.get(name,name),'Сравнение с':repl.get(ref,ref),'Выдач':n,
                'NDCG@10':x,'Разница':d,'Нижняя граница 95%':lo,'Верхняя граница 95%':hi})
    anchor=src.loc[(src.model=='blend99')&(src.reference=='blend99'),'ndcg'].iat[0]
    for k,mode in [('full','Полная'),('test_mix','Неполная')]:
        for s in alt.query("scenario==@k and stratum=='all'").itertuples():
            emit(mode,s.model,s.reference,s.n,s.ndcg,s.delta,s.low95,s.high95)
        if k=='full':
            for s in src.query("reference=='blend99'").itertuples():emit(mode,s.model,s.reference,s.n,s.ndcg,s.delta,s.low,s.high)
        else:
            emit(mode,'blend99','blend99',6397,anchor,0,0,0)
            for s in stress.query("scenario==@k and stratum=='all' and reference=='blend99'").itertuples():
                emit(mode,s.model,s.reference,s.n,anchor+s.delta,s.delta,s.low95,s.high95)
    pd.DataFrame(rows).to_csv(ROOT/'results_v102/gap/day0-to-day4.csv',index=False,sep=';',encoding='utf-8-sig',decimal=',',float_format='%.10f')
if __name__=='__main__':main()
