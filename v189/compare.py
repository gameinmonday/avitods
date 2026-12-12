"""Final five-day history including the V187, V188 and V189 variants."""
from v186.compare import ROOT,pd,ROWS as BASE,extend,read,finish
ROWS=BASE+[
 (187,'units/measure','V187 — перестановки слов и перевод единиц измерения'),
 (187,'units/reordered','V187 — перестановки слов'),
 (187,'units/stems','V187 — перестановки слов, единицы и усечение длинных слов'),
 (188,'choice/crowded','Штраф за два похожих товара с той же ценой и близким pCTR'),
 (188,'choice/price','Ценовое преимущество среди похожих товаров с близким pCTR'),
 (188,'choice/joint','Одинаковая цена и ценовое преимущество среди похожих товаров'),
 (189,'rhythm/elapsed','Время публикации относительно момента поиска'),
 (189,'rhythm/relative','Время публикации относительно остальных предложений'),
 (189,'rhythm/mid','Время публикации для объявлений возрастом 2–30 суток')]
def gap():
    prev=pd.read_csv(read(186,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    rows=[['Полная','V187 '+x.model,'V183',x.n,x.ndcg,x.delta,x.low95,x.high95] for x in pd.read_csv(read(187,'gap/full.csv')).itertuples()]
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/'results_v189/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,189);finish(189);gap()
