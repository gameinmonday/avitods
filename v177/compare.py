"""Add retrieval, contrast and robustness checks to the full per-day comparison."""
from v167.compare import ROWS as BASE,extend,read,pd,ROOT,finish
ROWS=BASE+[
 (168,'recover/affinity','Нейросеть для поиска второго просмотренного товара'),
 (168,'recover/recent','Сходство с товарами за последние 48 часов'),
 (168,'recover/linear','Линейная оценка сходства с просмотренным товаром'),
 (169,'seeds/average','Среднее семи сетей для сходства товаров'),
 (169,'seeds/short','Семь сетей только по недавним просмотрам'),
 (169,'seeds/fade','Среднее полного и недавнего сходства семи сетей'),
 (170,'inside/inside','Сеть сходства меняет только порядок первой десятки'),
 (170,'inside/recent','Сходство с недавними просмотрами внутри десятки'),
 (170,'inside/middle','Сеть сходства меняет только места с 4 по 10'),
 (171,'contrast/specific','Сходство за вычетом среднего по восьми контрольным товарам'),
 (171,'contrast/positive','Только превышение контрольного сходства'),
 (171,'contrast/recent','Контраст для просмотров за последние 48 часов'),
 (172,'seeds/average','Контраст V171 в среднем по семи инициализациям'),
 (172,'seeds/short','Семь сетей с контрастом за последние 48 часов'),
 (172,'seeds/fade','Полусумма двух средних поправок V171'),
 (173,'uniform/all_items','Среднее сходство по всей выдаче'),
 (173,'uniform/fresh','Сравнение со всей выдачей для недавних просмотров'),
 (173,'uniform/other_half','Сравнение со всеми товарами кроме восьми контрольных'),
 (176,'guard/majority','Контраст при поддержке двух из трёх прогнозов контакта'),
 (176,'guard/strict','Контраст при согласии всех прогнозов контакта'),
 (176,'guard/rescue','Контраст при поддержке хотя бы одного прогноза контакта'),
 (177,'anchors/fixed','Сохранение позиций всех ранее просмотренных объявлений'),
 (177,'anchors/segments','Перестановки в промежутках между просмотренными товарами'),
 (177,'anchors/first','Сохранение просмотренного объявления на первом месте')]
def gap():
    prev=pd.read_csv(read(163,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    rows=[]
    labels={'specific':'контраст','positive':'только бонус','recent':'недавние','affinity':'сходство','once':'один просмотр','fade':'полусумма','average':'среднее','short':'недавние','all_items':'все товары','other_half':'остальные товары','majority':'большинство','strict':'единогласно','rescue':'один голос','fixed':'фиксированные места','first':'первое место','segments':'промежутки'}
    for n in [177,176,173,172,171,169,168,165]:
        path='gap/full.csv' if n in [173,177] else 'gap/paired.csv'
        alt=pd.read_csv(read(n,path),dtype={'scenario':str})
        for x in alt[(alt.stratum=='all')&alt.reference.isin(['v161','v150','blend99'])].itertuples():
            if x.scenario not in ['full','test_mix']:continue
            label='Полная' if x.scenario=='full' else 'Неполная'
            name=f'V{n} {labels[x.model]}'
            rows.append([label,name,{'v161':'V161','blend99':'99/1','v150':'V150'}[x.reference],x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/'results_v177/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,177);finish(177);gap()
