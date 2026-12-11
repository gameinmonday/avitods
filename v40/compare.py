"""Five-day overall results with aligned deltas to V39."""
from v39.compare import ADDITIONS,table
from v30.compare import ROOT,csv,io,load
MORE=ADDITIONS+[
 (40,'implicit/multiple_seen','Признак есть у двух просмотренных объявлений'),
 (40,'implicit/priced','Признак и похожая цена у просмотренного товара'),
 (40,'implicit/implicit','Общие детали заголовков с просмотренными товарами')]
def compare(items=MORE,version=40):
    table(items,version)
    p=ROOT/f'results_v{version}/comparison.csv'
    rows=list(csv.reader(io.StringIO(p.read_text(encoding='utf-8-sig')),delimiter=';'))
    with p.open('w',encoding='utf-8-sig',newline='') as out:
        dest=csv.writer(out,delimiter=';',lineterminator='\n')
        dest.writerow([*rows[0],'Δ к V39','Δ к V40'])
        refs=[load(v,t)['all']['candidate'] for v,t in [(39,'rewrite/retain'),(40,'implicit/implicit')]]
        for row in rows[1:]:
            val=float(row[7].replace(',','.'))
            dest.writerow([*row,*[f'{val-ref:.10f}'.replace('.',',') for ref in refs]])
if __name__=='__main__':compare()
