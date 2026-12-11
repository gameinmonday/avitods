"""Append five-day comparison with V27 as an additional reference."""
from v27.compare import MORE,make,ROOT,load,csv,io
ADDED=MORE+[
 (28,'local/specialist','Специалист по выдачам, похожим на тест'),
 (28,'local/agreed','Поправка при согласии двух моделей'),
 (29,'spacing/surprise','Временные интервалы между публикациями'),
 (29,'spacing/catalog','Интервалы, цена и заголовок'),
 (29,'text/text_offer','Признаки рекламного текста и цены'),
 (30,'fresh/first_day','Все свежие объявления без истории открытий'),
 (30,'fresh/fresh','Объявление появилось после просмотра категории')]
def build(items=ADDED,version=30):
    old=ROOT/'results_v27/comparison.csv'
    prev=old.read_bytes() if old.exists() else None
    try:
        make(items)
        rows=list(csv.reader(io.StringIO(old.read_text(encoding='utf-8-sig')),delimiter=';'))
    finally:
        if prev is not None:old.write_bytes(prev)
        else:old.unlink(missing_ok=True)
    p=ROOT/f'results_v{version}/comparison.csv';p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('w',encoding='utf-8-sig',newline='') as out:
        dest=csv.writer(out,delimiter=';',lineterminator='\n')
        dest.writerow([*rows[0],'Δ к V27','Δ к V30'])
        refs=[load(v,t)['all']['candidate'] for v,t in [(27,'gate/domain'),(30,'fresh/fresh')]]
        for row in rows[1:]:
            val=float(row[7].replace(',','.'))
            dest.writerow([*row,*[f'{val-ref:.10f}'.replace('.',',') for ref in refs]])
    print(p,len(rows)-1)
if __name__=='__main__':build()
