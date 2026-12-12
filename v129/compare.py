"""Extend the historical table with price, temporal and listwise correction checks."""
from v123.compare import ROWS as BASE,extend,read,pd,ROOT
ROWS=BASE+[
 (124,'tails/both','Края ценового диапазона выдачи'),
 (124,'tails/bargain','Низкие цены относительно других объявлений'),
 (124,'tails/premium','Высокие цены относительно других объявлений'),
 (125,'boost/context','LightGBM с кросс-энтропией по выдачам и контекстом'),
 (125,'boost/layers','LightGBM только на поправках V114'),
 (125,'boost/calibrated','LightGBM с позицией и скором V109'),
 (126,'fan/double','Две подтверждённые связи с текущей выдачей'),
 (126,'fan/triad','Подтверждены все три связи между выдачами'),
 (126,'fan/outside','Связи с текущей выдачей без прямой цепочки'),
 (127,'intent/relative','V125 при высокой прогнозной доле контактов'),
 (127,'intent/absolute','V125 при высоком ожидаемом числе контактов'),
 (127,'intent/leaders','V125 по прогнозной доле контактов в десятке'),
 (128,'windows/two_windows','LightGBM на двух группах мест 1–5 и 6–15'),
 (128,'windows/head','LightGBM с обучением на местах 1–5'),
 (128,'windows/shortlist','LightGBM с обучением на местах 1–15'),
 (129,'prior/joint','Перенос цены и слов ранее просмотренного объявления'),
 (129,'prior/word','Перенос слов ранее просмотренного объявления'),
 (129,'prior/budget','Перенос цены ранее просмотренного объявления')]
def update_gap(ver,prevno,results):
    prev=pd.read_csv(read(prevno,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    rows=[]
    for no,name in results:
        alt=pd.read_csv(read(no,'gap/paired.csv'),dtype={'scenario':str})
        if 'stratum' in alt:alt=alt[alt.stratum=='all']
        for mode,label in [('full','Полная'),('test_mix','Неполная')]:
            for x in alt[alt.scenario==mode].itertuples():
                rows.append([label,name,{'v109':'V109','blend99':'99/1'}[x.reference],x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/f'results_v{ver}/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,129);update_gap(129,123,[(126,'V126')])
