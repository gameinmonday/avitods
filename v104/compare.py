"""Compare all historical five-day contenders with the V102 different-age rule."""
from v97.compare import ADDED,tabulate
from v21.compare import ROOT,load
import csv,io
ROWS=ADDED+[
 (100,'tilt/matched_price_tilt','Чувствительность pCTR к цене по общим объявлениям'),
 (101,'transitions/smooth','Плавное переключение V24 и V25'),
 (101,'transitions/all_pairs','Только V24 с последующими поправками V81'),
 (101,'transitions/all_repeat','Только V25 с последующими поправками V81'),
 (101,'transitions/soft_majority','Усреднение плавного и жёсткого переключения'),
 (102,'burst/burst','Публикации почти одновременно, включая равный возраст'),
 (102,'burst/different','Публикации почти одновременно при разном возрасте'),
 (102,'burst/unseen','Публикации почти одновременно без просмотренных товаров'),
 (103,'transition/progression','Смена ценового диапазона и переход на новую страницу'),
 (103,'transition/range','Смена ценового диапазона'),
 (103,'transition/paging','Повторный показ при стабильном диапазоне цен'),
 (104,'salience/salience','Необычная цена и расстояние до ближайшей цены'),
 (104,'salience/isolation','Отрыв цены от ближайшего предложения'),
 (104,'salience/tails','Крайние цены относительно среднего'),
 (104,'salience/relative','Отклонение цены от среднего с поправкой на ранг')]
def build(rows=ROWS,ver=104):
    tabulate(rows,ver)
    path=ROOT/f'results_v{ver}/comparison.csv'
    table=list(csv.reader(io.StringIO(path.read_text(encoding='utf-8-sig')),delimiter=';'))
    with path.open('w',encoding='utf-8-sig',newline='') as out:
        dest=csv.writer(out,delimiter=';',lineterminator='\n')
        dest.writerow([*table[0],'Δ к V102'])
        ref=load(102,'burst/different')['all']['candidate']
        for row in table[1:]:
            x=float(row[7].replace(',','.'))-ref
            dest.writerow([*row,f'{(0 if abs(x)<5e-11 else x):.10f}'.replace('.',',')])
if __name__=='__main__':build()
