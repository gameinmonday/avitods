from v81.compare import ADDED,make
from v21.compare import ROOT,load
import csv,io
ROWS=ADDED+[
 (82,'protect/veto','Все три сети отменяют ценовую поправку при риске для контактов'),
 (82,'protect/consent','Две сети отменяют ценовую поправку'),
 (82,'protect/gain','Ожидаемая оценка трёх сетей для отмены поправки'),
 (83,'median_pairs/pair_posterior','Цены пар товаров при двух просмотрах в категории'),
 (83,'median_pairs/exact_pairs','Пары с точным совпадением медианы'),
 (83,'median_pairs/unconditioned','Цены других товаров без условия на медиану'),
 (84,'early_view/early_view','Товары после раннего просмотра новой публикации'),
 (84,'early_view/repeat','Ранний просмотр и возврат к товару'),
 (84,'early_view/replacement','Другие новые товары после раннего просмотра'),
 (85,'normalized/veto','Отмена перестановки по прогнозу нормированного вклада'),
 (85,'normalized/utility','Решение по прогнозу нормированного вклада'),
 (85,'normalized/blend','В смеси 1% логарифма нормированного вклада V85'),
 (86,'contact/veto','Отмена перестановки по прогнозу V86'),
 (86,'contact/utility','Решение по прогнозу V86'),
 (86,'contact/blend','В смеси 1% логарифма ожидаемого веса V86'),
 (87,'networks/tiny85','Микромодель V85 с нормировкой на идеальную DCG'),
 (87,'networks/tiny86','Контрольная микромодель V86 для контакта'),
 (87,'networks/engage85','Открытия и контакты вместе в первой части V85'),
 (87,'networks/engage86','Открытия и контакты вместе в первой части V86'),
 (87,'conditional/conditional','Прогноз действия V6 и условный вклад V85'),
 (87,'conditional/linear_gain','Смесь с 1% прогноза V85'),
 (87,'conditional/ratio','Поправка по отношению нормированного и обычного вклада'),
 (88,'duel/substitute_duel','Парный бустинг для похожих объявлений'),
 (89,'peer/original_net','Повтор исходной DeepSets'),
 (89,'peer/price_net','DeepSets с группами по цене'),
 (89,'peer/peer','Две DeepSets в равных долях'),
 (89,'peer/replace','Замена DeepSets в ансамбле'),
 (89,'peer/ballot','Группы по цене только для голоса DeepSets')]
def tabulate(rows=ROWS,ver=89):
    make(rows,ver)
    path=ROOT/f'results_v{ver}/comparison.csv'
    table=list(csv.reader(io.StringIO(path.read_text(encoding='utf-8-sig')),delimiter=';'))
    with path.open('w',encoding='utf-8-sig',newline='') as out:
        dest=csv.writer(out,delimiter=';',lineterminator='\n')
        dest.writerow([*table[0],'Δ к V81'])
        ref=load(81,'window/two_days')['all']['candidate']
        for row in table[1:]:
            x=float(row[7].replace(',','.'))-ref
            dest.writerow([*row,f'{(0 if abs(x)<5e-11 else x):.10f}'.replace('.',',')])
if __name__=='__main__':tabulate()
