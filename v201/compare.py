"""Five days, plus the strict D0 to D4 check."""
from v189.compare import ROOT,pd,ROWS as BASE,extend,read,finish as before
CHOSEN='Последовательность просмотров и перестановка похожих названий внутри десятки'
ROWS=BASE+[
 (190,'tilt/conditional','Сходство с запросом без общей темы названий'),
 (190,'tilt/favorite','Сходство с товарами с высоким pCTR'),
 (190,'tilt/teacher','Оценка относительного pCTR по словам запроса и названия'),
 (191,'value/excess','Дополнительная ценность контакта с учётом идеальной выдачи'),
 (191,'value/signed','Разница оценок ценности контакта'),
 (191,'value/credible','Консервативная поправка на ценность контакта'),
 (192,'pairs/pair_choice','Парный выбор контакта среди открытых карточек'),
 (192,'pairs/cutoff','Парный выбор около границы десятки'),
 (192,'pairs/open_guard','Парный выбор с защитой открытий'),
 (193,'interior/inside','Контактный прогноз внутри десятки'),
 (193,'interior/unanimous','Согласованный контактный прогноз внутри десятки'),
 (193,'interior/normalized','Нормированный прогноз контакта внутри десятки'),
 (193,'consensus/stable','Устойчивость контрольных прогнозов контакта'),
 (193,'consensus/unanimity','Единогласный выбор нескольких оценок контакта'),
 (193,'consensus/paired','Парное сравнение нескольких оценок контакта'),
 (194,'interval/sequence','Порядок соседних прошлых просмотров'),
 (194,'interval/following','Бонус за более поздний просмотр в пределах десяти минут'),
 (194,'interval/preceding','Поправка для более раннего просмотра в пределах десяти минут'),
 (195,'drift/persistent','Устойчивое преимущество pCTR в повторных выдачах'),
 (195,'drift/promotion','Рост pCTR в повторных выдачах'),
 (195,'drift/innovation','Неожиданное изменение pCTR'),
 (196,'history/combined','Спрос и нехватка товаров по сторонам личной медианы цены'),
 (196,'history/supply','Нехватка конкурентов по сторонам личной медианы цены'),
 (196,'history/pctr_gap','Сдвиг цен конкурентов после взвешивания по pCTR'),
 (196,'interior/middle','Спрос и нехватка товаров по сторонам личной медианы на местах 4–10'),
 (196,'interior/middle_supply','Нехватка конкурентов по сторонам медианы на местах 4–10'),
 (196,'interior/middle_gap','Сдвиг по pCTR конкурентов на местах 4–10'),
 (197,'bounds/inside','Вариативные названия только на местах 2–10'),
 (197,'bounds/direct','Прямые замены на дешёвую копию на границах'),
 (197,'bounds/box','Вариативные названия только на местах 4–10'),
 (198,'slate/reordered','Перестановки слов только внутри десятки'),
 (198,'slate/measure','Единицы измерения и перестановки слов внутри десятки'),
 (198,'slate/stems','Усечение слов и единицы измерения внутри десятки'),
 (199,'middle/middle','Две ценовые поправки для коротких одинаковых названий'),
 (199,'middle/moderate','Бонус при цене до двух минимумов среди коротких копий'),
 (199,'middle/high','Штраф за цену свыше двух минимумов среди коротких копий'),
 (199,'middle/common','Штраф за единую цену коротких копий'),
 (201,'sequence/follow',CHOSEN),
 (201,'sequence/locked','Обе поправки при фиксированном составе десятки V183'),
 (201,'sequence/converted','Последовательность просмотров и приведение единиц внутри десятки')]
def finish(v):
    before(v)
    p=ROOT/f'results_v{v}/comparison.csv'
    t=pd.read_csv(p,sep=';',decimal=',',encoding='utf-8-sig')
    val=t['Итого дни 0–4']
    t['Δ к V201']=val-val[t['Кандидат']==CHOSEN].item()
    t.to_csv(p,index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
def gap():
    prev=pd.read_csv(read(189,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    rows=[]
    for v in [*range(190,200),201]:
        for sub in (['gap','consensus_gap'] if v==193 else ['gap']):
            rows.extend([['Полная',f'V{v} '+x.model,'V183',x.n,x.ndcg,x.delta,x.low95,x.high95] for x in pd.read_csv(read(v,sub+'/full.csv')).itertuples()])
        if v in (194,198):
            t=pd.read_csv(read(v,'gap/paired.csv'))
            t=t[(t.stratum=='all')&(t.reference=='v183')]
        elif v in (196,199,201):t=pd.read_csv(read(v,'checks/gap.csv'))
        else:continue
        rows.extend([['Неполная',f'V{v} '+x.model,('V198 reordered' if v==199 else 'V183'),x.n,x.ndcg,x.delta,x.low95,x.high95] for x in t[t.scenario=='test_mix'].itertuples()])
    extra=pd.read_csv(read(196,"interior_checks/gap.csv"))
    rows.extend([["Неполная",f"V196 "+x.model,"V183",x.n,x.ndcg,x.delta,x.low95,x.high95] for x in extra[extra.scenario=="test_mix"].itertuples()])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/'results_v201/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,201);finish(201);gap()
