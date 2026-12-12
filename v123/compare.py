"""Extend the public five-date and temporal-gap tables through the transfer study."""
import pandas as pd
from v120.compare import ROWS as BASE,extend
from v21.compare import ROOT
ROWS=BASE+[
 (121,'returning/delayed','Просмотры несколько дней назад'),
 (121,'returning/once','Один просмотр несколько дней назад'),
 (121,'returning/repeated','Несколько просмотров несколько дней назад'),
 (122,'protect/podium','V118 с сохранением первой тройки V109'),
 (122,'protect/winner','V118 с сохранением первого места V109'),
 (122,'protect/cutoff','V118 с сохранением первых девяти мест V109'),
 (123,'transfer/split','Разность прогнозов V120 и V109 при голосовании 3 к 4'),
 (123,'transfer/wider','Разность прогнозов при голосовании 3 к 4 или 2 к 5'),
 (123,'transfer/global_delta','Разность прогнозов для всей выдачи')]
def read(k,path):
    src=ROOT/f'results_v{k}'/path
    return src if src.is_file() else ROOT/f'v{k}/reference'/path
def gap():
    prev=pd.read_csv(read(111,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    rows=[]
    for no in (118,122):
        alt=pd.read_csv(read(no,'gap/paired.csv'),dtype={'scenario':str})
        if no==118:alt=alt[alt.stratum=='all']
        for mode,label in [('full','Полная'),('test_mix','Неполная')]:
            for x in alt[alt.scenario==mode].itertuples():
                rows.append([label,f'V{no}',{'v109':'V109','blend99':'99/1'}[x.reference],x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    dest=ROOT/'results_v123/day0-to-day4.csv'
    dest.parent.mkdir(parents=True,exist_ok=True)
    table.to_csv(dest,index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,123);gap()
