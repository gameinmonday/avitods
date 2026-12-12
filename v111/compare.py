"""Extend the five-day table and temporal stress tables to V109."""
import csv,io
import pandas as pd
from v110.compare import ROWS as PREV,build
from v21.compare import ROOT,load
ROWS=PREV+[
 (111,'contacts/conditional','Сохранить перестановку при росте доли контактов'),
 (111,'contacts/agreement','Сохранить перестановку при согласии трёх сетей о росте доли контактов'),
 (111,'contacts/intensity','Сохранить перестановку при росте вероятности контакта в полтора раза')]
def extend(rows=ROWS,ver=111):
    build(rows,ver)
    path=ROOT/f'results_v{ver}/comparison.csv'
    table=list(csv.reader(io.StringIO(path.read_text(encoding='utf-8-sig')),delimiter=';'))
    with path.open('w',encoding='utf-8-sig',newline='') as out:
        dest=csv.writer(out,delimiter=';',lineterminator='\n')
        dest.writerow([*table[0],'Δ к V109'])
        ref=load(109,'combined/veto')['all']['candidate']
        for row in table[1:]:
            x=float(row[7].replace(',','.'))-ref
            dest.writerow([*row,f'{(0 if abs(x)<5e-11 else x):.10f}'.replace('.',',')])
def gap():
    p=ROOT/'results_v102/gap/day0-to-day4.csv'
    if not p.is_file():p=ROOT/'v102/reference/gap/day0-to-day4.csv'
    prev=pd.read_csv(p,sep=';',decimal=',',encoding='utf-8-sig')
    p=ROOT/'results_v109/gap/paired.csv'
    if not p.is_file():p=ROOT/'v109/reference/gap/paired.csv'
    alt=pd.read_csv(p)
    rows=[]
    for mode,label in [('full','Полная'),('test_mix','Неполная')]:
        for x in alt.query("scenario==@mode and stratum=='all'").itertuples():
            rows.append([label,'V109',{'v102':'V102','blend99':'99/1'}[x.reference],x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    dest=ROOT/'results_v111/day0-to-day4.csv'
    dest.parent.mkdir(parents=True,exist_ok=True)
    table.to_csv(dest,index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend();gap()
