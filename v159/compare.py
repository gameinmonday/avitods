"""Joint table through the anonymous activity test and V156 gap audit."""
from v156.compare import ROWS as BEFORE,extend,read,pd,ROOT,finish
ROWS=BEFORE+[
 (157,'workshop/workshop','Ремонт или дешёвый товар на разбор среди обычных предложений'),
 (157,'workshop/service','Только услуги вместо товара'),
 (157,'workshop/donor','Только недорогие неисправные товары или доноры'),
 (159,'activity/increment','Совпадение роста счётчиков просмотров'),
 (159,'activity/recent','Рост счётчиков с недавним просмотром категории'),
 (159,'activity/longer','Рост счётчиков за шесть часов')]
def gap():
    prev=pd.read_csv(read(150,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    alt=pd.read_csv(read(156,'gap/paired.csv'),dtype={'scenario':str})
    rows=[]
    for x in alt[alt.stratum=='all'].itertuples():
        if x.scenario not in ['full','test_mix']:continue
        label='Полная' if x.scenario=='full' else 'Неполная'
        name={'reduce':'V156','edit':'V156 только снижение','price':'V156 любая смена цены'}[x.model]
        rows.append([label,name,{'v109':'V109','v146':'V146','blend99':'99/1','v150':'V150'}[x.reference],x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/'results_v159/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,159);finish(159);gap()
