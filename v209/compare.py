"""Five-day and strict time-gap reports through V209."""
from v201.compare import ROOT,pd,ROWS as BASE,extend,read,finish as before
CHOSEN='Конкуренция похожих публикаций, затем баланс цен на местах 4–10'
NEW=[
 (202,'ensemble/conditional','Пять текстовых сетей, близость товара к запросу с учётом соседей'),
 (202,'ensemble/favorite','Пять текстовых сетей, близость к предложениям с высоким pCTR'),
 (202,'ensemble/teacher','Пять текстовых сетей, прогноз относительного pCTR')]
for key,label in [('first','Одно обучение'),('averaged','Среднее трёх обучений')]:
    NEW.extend([(203,key+'/'+k,label+' V203. '+name) for k,name in [
       ('context','Внимание к похожим товарам'),('plain','Внимание без заданных связей'),('isolated','Без слоя внимания'),
       ('delta','Только разница с локальным прогнозом'),('mixture','Внимание со сменой состава десятки'),
       ('middle','Внимание на местах 4–10'),('conversion','Открытие и условная вероятность контакта')]])
NEW.extend([
 (204,'catalog/directed','Похожие объявления в пределах суток с учётом направления конкуренции'),
 (204,'catalog/free','Похожие объявления за сутки со сменой состава десятки'),
 (204,'catalog/copy','Совпадение названий у похожих публикаций'),
 (204,'catalog/dense','Несколько похожих публикаций без ограничения по времени'),
 (204,'catalog/series','Одинаковая цена и серия похожих публикаций'),
 (205,'coupled/joint','Цены коротких копий поверх V201'),
 (205,'coupled/guard','Защита лидера V201 при конкуренции коротких копий'),
 (205,'coupled/common','Общая цена коротких копий поверх V201'),
 (205,'coupled/combined','Защита лидера и общая цена коротких копий'),
 (206,'interior/middle','V201 и спрос по сторонам личной медианы на местах 4–10'),
 (206,'interior/middle_supply','V201 и нехватка конкурентов на местах 4–10'),
 (206,'interior/middle_gap','V201 и сдвиг цен конкурентов по pCTR на местах 4–10'),
 (207,'nested/topic','Групповой LightGBM по словам сверх запроса'),
 (207,'nested/budget','Групповой LightGBM по диапазонам цен'),
 (207,'nested/history','Групповой LightGBM по истории категории'),
 (207,'nested/pooled','Среднее по трём способам группировки альтернатив'),
 (207,'nested/inside','Три способа группировки альтернатив на местах 4–10'),
 (207,'nested/flat','Контрольный LightGBM по отдельным объявлениям'),
 (208,'witness/visible','Дешёвая копия уже в десятке V201'),
 (208,'witness/direct','Дешёвая копия имеет не меньший pCTR'),
 (208,'witness/both','Дешёвая копия в десятке и с не меньшим pCTR'),
 (208,'witness/corrective','Разногласие цены копии и pCTR'),
 (209,'combined/joint',CHOSEN),
 (209,'combined/reversed','Баланс цен на местах 4–10, затем конкуренция похожих публикаций'),
 (209,'combined/protected','Конкуренция и баланс цен вместе только на местах 4–10')])
ROWS=BASE+NEW
def finish(v):
    before(v)
    p=ROOT/f'results_v{v}/comparison.csv'
    t=pd.read_csv(p,sep=';',decimal=',',encoding='utf-8-sig')
    val=t['Итого дни 0–4']
    for k,name in [(204,NEW[17][2]),(206,NEW[26][2]),(209,CHOSEN)]:
        t[f'Δ к V{k}']=val-val[t['Кандидат']==name].item()
    t.to_csv(p,index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
def gap():
    prev=pd.read_csv(read(201,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    rows=[]
    for v,path,label in NEW:
        trial,key=path.split('/')
        p={202:'gap/full.csv',203:trial+'/gap.csv',207:'nested/gap.csv',209:'combined/gap.csv'}.get(v,'gap/vs_v201.csv')
        t=pd.read_csv(read(v,p))
        ref='V183' if v==202 else 'V201'
        name=f'V{v} '+(path if v==203 else key)
        q=t[t.model==key]
        assert len(q)==1,(v,key)
        x=q.iloc[0]
        rows.append(['Полная',name,ref,x.n,x.ndcg,x.delta,x.low95,x.high95])
        if v in [204,205,206,208,209]:
            t=pd.read_csv(read(v,'checks_v201/gap.csv' if v==206 else 'checks/gap.csv'))
            if v==209:t=t[t.ref=='v201']
            for x in t[(t.model==key)&(t.scenario=='test_mix')].itertuples():
                rows.append(['Неполная',name,ref,x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/'results_v209/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,209);finish(209);gap()
