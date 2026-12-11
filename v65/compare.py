"""Extend the existing table with a V59 difference column and chronological ablations."""
from v59.compare import ROWS,make
from v21.compare import ROOT,load
import io,csv
MORE=ROWS+[
 (60,'specialist','Специализация объявления по прошлым запросам'),
 (60,'other_wording','Слова других прошлых формулировок'),
 (60,'exact_share','Доля показов по точной формулировке'),
 (61,'age/decay','Снижение бонуса по календарным дням'),
 (61,'age/relative','Снижение бонуса по дате в архиве'),
 (61,'age/latest','Только последняя дата архива'),
 (62,'earlier/earlier','Показ в тот же день в другой локации'),
 (62,'earlier/other_context','Показ в тот же день в другом контексте'),
 (62,'earlier/hour','Показ в другой локации час назад или ранее'),
 (63,'scarcity/scarce','Редкость повторного появления товара'),
 (63,'scarcity/by_age','Редкость среди объявлений близкого возраста'),
 (63,'scarcity/crowded','Преимущество среди частых повторов'),
 (64,'market/market','Цена относительно прежних выдач по запросу'),
 (64,'market/extreme','Только отклонения цены от рыночного диапазона'),
 (64,'market/center','Цена у центра диапазона'),
 (65,'router/router','Нейросеть для изменения весов девяти моделей'),
 (65,'router/constant','Общие обученные веса девяти моделей'),
 (65,'router/interaction','Только изменения весов от контекста выдачи')]
def build(items=MORE,version=65):
    make(items,version)
    p=ROOT/f'results_v{version}/comparison.csv'
    rows=list(csv.reader(io.StringIO(p.read_text(encoding='utf-8-sig')),delimiter=';'))
    with p.open('w',encoding='utf-8-sig',newline='') as out:
        dest=csv.writer(out,delimiter=';',lineterminator='\n')
        dest.writerow([*rows[0],'Δ к V59'])
        ref=load(59,'rediscovery/affordable')['all']['candidate']
        for row in rows[1:]:
            delta=float(row[7].replace(',','.'))-ref
            dest.writerow([*row,f'{(0 if abs(delta)<5e-11 else delta):.10f}'.replace('.',',')])
if __name__=='__main__':build()
