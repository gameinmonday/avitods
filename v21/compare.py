"""Append new five-day results, checking every denominator and reference score."""
import csv,json
from pathlib import Path
import numpy as np
from v19.bench import ROOT
from v9.summarize import packed
ROWS=[
 (19,'graph/report','Общие объявления в прошлых выдачах'),
 (19,'neural/report','Самовнимание и мягкое распределение позиций'),
 (19,'semantic/report','Совместимость модели автомобиля и детали'),
 (19,'offer/bulk','Почти одновременная публикация'),
 (19,'offer/revisit','Повторные открытия в предыдущие дни'),
 (19,'offer/roundness','Округление цены'),
 (19,'offer/budget','Близость к медиане цен покупателя'),
 (19,'offer/zero','Нулевой pCTR'),
 (19,'offer/joint','Все пять поправок к предложению'),
 (20,'boost/report','Бустинг на соседних позициях'),
 (20,'past/past_pctr','Изменение pCTR внутри дня'),
 (20,'recent/flat','Одинаковый штраф за недавний повтор'),
 (20,'recent/partial','Одинаковый штраф при частичном повторе'),
 (20,'recent/recent','Время между показами и доля повторов'),
 (21,'fatigue/no_prior_views','Без штрафа после прошлых открытий'),
 (21,'fatigue/context','Поправка на изменение pCTR'),
 (21,'fatigue/selective','Избирательный штраф за повторный показ'),
]
def load(v,path):
    src=ROOT/f'results_v{v}'/(path+'.json')
    if not src.is_file():src=ROOT/f'v{v}/reference'/(path+'.json')
    return json.loads(src.read_text())
def create(rows=ROWS):
    first=ROOT/'results_v9/five_days_comparison.csv'
    if not first.is_file():first=ROOT/'v9/reference/five_days_comparison.csv'
    with first.open(encoding='utf-8-sig',newline='') as f:header,*old=csv.reader(f,delimiter=';')
    n=[6577,6422,5958,5938,6397]
    v3,anchor,base=[float(old[i][7].replace(',','.')) for i in [0,1,21]]
    assert abs(base-.3109258614)<1e-10
    extra=[]
    for v,path,label in rows:
        day=load(v,path)['days']
        score=[day[str(d)]['candidate'] for d in range(5)]
        assert [x.get('eligible',x.get('n')) for x in [day[str(t)] for t in range(5)]]==n
        ver,name,*a=packed(label,f'V{v}',score,n,anchor,v3)
        extra.append([ver,name,*[f'{b:.10f}'.replace('.',',') for b in a]])
    p=ROOT/'results_v21/comparison.csv'
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,delimiter=';')
        writer.writerow([*header,'Δ к V15'])
        for row in old+extra:
            writer.writerow([*row,f"{float(row[7].replace(',','.'))-base:.10f}".replace('.',',')])
    print(p,len(old+extra))
if __name__=='__main__':create()
