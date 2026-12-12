"""Five-day OOF results through the Russian grammar and market studies."""
from v129.compare import ROWS as BASE,extend,read,pd,ROOT
ROWS=BASE+[
 (130,'decision/confidence','Микросеть с весами по согласию семи моделей'),
 (130,'decision/constant','Микросеть с увеличенным вчетверо весом учителей'),
 (130,'decision/veto','Проверка перестановки по V130 с весами согласия'),
 (130,'decision/joint','Совместная проверка по V130 и V109'),
 (130,'decision/control','Проверка по V130 с равными весами'),
 (131,'visibility/prior','Штраф по заметности при первом показе'),
 (131,'visibility/both','Штраф по заметности при первом и текущем показах'),
 (131,'visibility/stable','Ослабление штрафа при росте процентиля pCTR'),
 (132,'decision/adaptive','Микросеть с обучаемыми весами конкурентов'),
 (132,'decision/uniform','Микросеть с равными весами конкурентов'),
 (132,'decision/veto','Проверка перестановки по V132 с обучаемыми весами'),
 (132,'decision/joint','Совместная проверка по V132 и V109'),
 (132,'decision/control','Проверка по V132 с равными весами'),
 (133,'nest/competing','Конкуренция между близкими предложениями'),
 (133,'nest/exact','Конкуренция только при совпадении заголовков'),
 (133,'nest/symmetric','Одинаковый штраф за сходство'),
 (134,'grammar/governed','Зависимое существительное в заголовке'),
 (134,'grammar/strict','Зависимое существительное с предлогом'),
 (134,'grammar/ambiguous','Неоднозначные формы родительного падежа'),
 (135,'market/support','Бонус за сходные предложения с поправкой на пакеты'),
 (135,'market/reverse','Бонус за сходные предложения'),
 (135,'market/paraphrase','Бонус за сходство при отличающемся заголовке'),
 (136,'decision/margin','Микросеть по разрывам логарифмов вероятностей'),
 (136,'decision/strong','Микросеть с коэффициентом учителей 13,6'),
 (136,'decision/veto','Проверка по прогнозу разрывов V136'),
 (136,'decision/joint','Совместная проверка по V136 и V109'),
 (136,'decision/control','Проверка по V136 с коэффициентом 13,6'),
 (137,'pairs/local','Парный LightGBM с весом изменения NDCG до трёх мест'),
 (137,'pairs/adjacent','Парный LightGBM на соседних местах'),
 (137,'pairs/undiscounted','Парный LightGBM без позиционного дисконта'),
 (139,'dominance/share','Штраф по доле заголовков с прямым упоминанием'),
 (139,'dominance/price','Штраф по ценам товаров с прямым упоминанием'),
 (139,'dominance/both','Штраф по доле и ценам прямых упоминаний')]
def gap():
    prev=pd.read_csv(read(129,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    alt=pd.read_csv(read(131,'gap/paired.csv'),dtype={'scenario':str})
    rows=[]
    for x in alt[alt.stratum=='all'].itertuples():
        if x.scenario not in ['full','test_mix']:continue
        label='Полная' if x.scenario=='full' else 'Неполная'
        rows.append([label,f'V131 {x.model}',{'v109':'V109','blend99':'99/1'}[x.reference],x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/'results_v139/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,139);gap()
