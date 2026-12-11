"""Append V71-V80 experiments, including all dates and differences from V67 and V79."""
from v70.compare import EXTENDED,build
from v21.compare import ROOT,load
import csv,io
ROWS=EXTENDED+[
 (71,'jackknife/jackknife','Веса по потерям от удаления модели'),
 (71,'jackknife/shifted','Веса по потерям с поправкой на сдвиг'),
 (71,'jackknife/damped','Слабая поправка по потерям'),
 (72,'category/pooled','Отклонения весов по категориям и общая поправка'),
 (72,'category/local','Только отклонения в категории'),
 (72,'category/global_only','Только общая поправка к весам'),
 (73,'neighbors/neighbors','Соседние места с прогнозом контакта и поддержкой категории'),
 (73,'neighbors/agree','Перестановка при согласии по знаку'),
 (73,'neighbors/first','Повтор правила V16 для первой пары'),
 (74,'sparse_seed/hash_ensemble','Два хеша в линейной модели с дня 2'),
 (74,'sparse_seed/hash_only','Замена хеша с дня 2'),
 (74,'sparse_seed/hash_ensemble_full','Два хеша на пяти днях'),
 (75,'modifiers/modifiers','Отклик по словам в заголовке с учётом запроса и категории'),
 (75,'modifiers/word','Общий отклик по слову'),
 (75,'modifiers/query_word','Отклик по слову в рамках того же запроса'),
 (76,'utility/utility','Ожидаемое изменение NDCG по трём сетям'),
 (76,'utility/linear','Ожидаемое изменение DCG по трём сетям'),
 (76,'utility/strict','Ожидаемое изменение NDCG при шести голосах'),
 (77,'ballot/vote_only','Два хеша только при голосовании'),
 (77,'ballot/both','Совпадение голосов двух хешей'),
 (77,'ballot/mixture_only','Новая смесь с прежним голосованием'),
 (77,'ballot/fixed_hard','Новая смесь при фиксированном ранжировщике топ-16'),
 (77,'ballot/full','Проверка воспроизведения двух хешей V74'),
 (78,'market/related','Связь локаций по общему ассортименту'),
 (78,'market/reach','Обратный знак связи локаций'),
 (78,'market/isolated','Только слабосвязанные локации'),
 (79,'price_anchor/recent_budget','Цена недавнего просмотра относительно медианы'),
 (79,'price_anchor/confirmed_last','Только последний просмотр в категории'),
 (79,'price_anchor/without_decay','Цена последнего просмотра без поправки на давность'),
 (80,'occlusion/supported','Пропущенные повторы с подтверждением другими товарами'),
 (80,'occlusion/adjacent','Пропущенные повторы без подтверждения'),
 (80,'occlusion/extended','Повторы за четыре часа')]
def make(rows=ROWS,version=80):
    build(rows,version)
    p=ROOT/f'results_v{version}/comparison.csv'
    table=list(csv.reader(io.StringIO(p.read_text(encoding='utf-8-sig')),delimiter=';'))
    with p.open('w',encoding='utf-8-sig',newline='') as out:
        dest=csv.writer(out,delimiter=';',lineterminator='\n')
        dest.writerow([*table[0],'Δ к V67','Δ к V79'])
        refs=[load(v,k)['all']['candidate'] for v,k in [(67,'bag/mean_cutoff'),(79,'price_anchor/recent_budget')]]
        for row in table[1:]:
            delta=[float(row[7].replace(',','.'))-ref for ref in refs]
            dest.writerow([*row,*[f'{(0 if abs(x)<5e-11 else x):.10f}'.replace('.',',') for x in delta]])
if __name__=='__main__':make()
