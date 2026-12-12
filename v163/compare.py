"""Comparisons through the title-based price estimator and the V161 release."""
from v159.compare import ROWS as BASE,extend,read,pd,ROOT,finish as score150
CHOSEN='Повторные просмотры давнего объявления'
ROWS=BASE+[
 (160,'credible/credible','Контакт и согласие трёх сетей при малом разрыве'),
 (160,'credible/border','Подтверждённый прогноз контакта на границе десятки'),
 (160,'credible/proportional','Перестановка с учётом относительного роста контактов'),
 (161,'vintage/established','Бонус за просмотр объявления, которому уже было больше 90 дней'),
 (161,'vintage/single','Только один просмотр давнего объявления'),
 (161,'vintage/repeated',CHOSEN),
 (162,'audience/selective','Явное расхождение и избыточное совпадение аудитории товара'),
 (162,'audience/conflict','Явное расхождение мужских и женских товаров при подходящей альтернативе'),
 (162,'audience/redundant','Снижение веса совпадения возраста и пола в описании товара'),
 (163,'price/tier','Цена по заголовку и ценовой диапазон выдачи'),
 (163,'price/bargain','Высокая оценка цены по заголовку и низкая цена в выдаче'),
 (163,'price/premium','Высокая оценка цены по заголовку и высокая цена в выдаче')]
def finish(v):
    score150(v)
    p=ROOT/f'results_v{v}/comparison.csv'
    t=pd.read_csv(p,sep=';',decimal=',',encoding='utf-8-sig')
    val=t['Итого дни 0–4']
    t['Δ к V161']=val-val[t['Кандидат']==CHOSEN].item()
    t.to_csv(p,index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
def gap():
    prev=pd.read_csv(read(159,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    rows=[]
    for n in [161,162]:
        alt=pd.read_csv(read(n,'gap/paired.csv'),dtype={'scenario':str})
        for x in alt[alt.stratum=='all'].itertuples():
            if x.scenario not in ['full','test_mix']:continue
            label='Полная' if x.scenario=='full' else 'Неполная'
            name={'repeated':'V161','conflict':'V162 расхождение'}[x.model]
            rows.append([label,name,{'v109':'V109','v146':'V146','blend99':'99/1','v150':'V150'}[x.reference],x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/'results_v163/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,163);finish(163);gap()
