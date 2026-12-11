"""Recreate the full comparison table from archived query counts and scores."""
from v22.compare import ROOT,EXTRA,ROWS,create
from v19.bench import write
from v21.compare import load
import csv,io
MORE=[(27,'gate/domain','Выбор V24 или V25 по сходству выдач'),
      (27,'gate/joint','Выбор V26 или V25 по сходству выдач')]
def make(more=MORE):
    file=ROOT/'results_v21/comparison.csv'
    prior=file.read_bytes() if file.exists() else None
    try:
        create(ROWS+EXTRA+more)
        rows=list(csv.reader(io.StringIO(file.read_text(encoding='utf-8-sig')),delimiter=';'))
    finally:
        if prior is not None:file.write_bytes(prior)
        else:file.unlink(missing_ok=True)
    p=ROOT/'results_v27/comparison.csv';p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('w',encoding='utf-8-sig',newline='') as out:
        dest=csv.writer(out,delimiter=';',lineterminator='\n')
        dest.writerow([*rows[0],'Δ к V25','Итого дни 3–4'])
        ref=load(25,'micro/micro')['all']['candidate']
        for row in rows[1:]:
            val=lambda i:float(row[i].replace(',','.'))
            late=(val(5)*5938+val(6)*6397)/(5938+6397)
            dest.writerow([*row,f'{val(7)-ref:.10f}'.replace('.',','),f'{late:.10f}'.replace('.',',')])
    print(p)
if __name__=='__main__':make()
