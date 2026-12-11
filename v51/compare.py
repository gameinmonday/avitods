from v45.compare import NEW,compare
AFTER=NEW+[
 (46,'protect/protected','Мягкая защита контактов и смесь штрафов'),
 (46,'protect/guard_only','Защита контактов в V45'),
 (46,'protect/template_guard','Защита контактов в V41'),
 (47,'posterior/posterior','Отклонение от ожидаемого отклика в прошлом'),
 (47,'posterior/listing','Отклонение отклика на то же объявление'),
 (47,'posterior/name_only','Отклонение отклика на тот же заголовок'),
 (48,'short/short','Повторы цен у коротких заголовков'),
 (48,'short/unusual','Только необычная повторная цена'),
 (48,'short/confirmed','Не менее двух копий короткого заголовка'),
 (49,'clock/offset','Поправка возраста на три часа'),
 (49,'clock/onset','Три часа для сравнения дат'),
 (49,'clock/first_hours','Первые шесть часов после поправки'),
 (50,'periodic/periodic','Периодические публикации с похожими ценами'),
 (50,'periodic/daily','Публикации в одно время суток'),
 (50,'periodic/all_times','Часовая и суточная периодичность'),
 (51,'tiny/none','Нулевой вес микромодели в начальной смеси'),
 (51,'tiny/half','Микромодель 0,5% в начальной смеси'),
 (51,'tiny/more','Микромодель 1,5% в начальной смеси'),
 (51,'tiny/double','Микромодель 2% в начальной смеси'),
 (51,'tiny/five','Микромодель 5% в начальной смеси')]
def make(items=AFTER,version=51):
    import csv,io
    from v30.compare import ROOT,load
    compare(items,version)
    p=ROOT/f'results_v{version}/comparison.csv'
    rows=list(csv.reader(io.StringIO(p.read_text(encoding='utf-8-sig')),delimiter=';'))
    with p.open('w',encoding='utf-8-sig',newline='') as out:
        dest=csv.writer(out,delimiter=';',lineterminator='\n')
        dest.writerow([*rows[0],'Δ к V45'])
        ref=load(45,'catalog/catalog')['all']['candidate']
        for row in rows[1:]:
            gap=float(row[7].replace(',','.'))-ref
            row=[('0,0000000000' if c=='-0,0000000000' else c) for c in row]
            dest.writerow([*row,f'{(0. if abs(gap)<5e-11 else gap):.10f}'.replace('.',',')])
if __name__=='__main__':make()
