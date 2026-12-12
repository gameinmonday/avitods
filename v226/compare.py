"""Five-day and strict time-gap reports, with a direct comparison to V222."""
from v209.compare import ROOT,pd,ROWS as BASE,extend,read,finish as before
NEW=[]
def add(v,folder,**names):
    NEW.extend((v,folder+'/'+k,title) for k,title in names.items())
add(210,'duel',exchange='Парная сеть, обмен оценками внутри десятки',duel='Парная сеть, полный прогноз внутри десятки',
    local='Парная сеть без обмена между соседями',message='Парная сеть без сглаженного NDCG',
    unrestricted='Парная сеть со сменой состава десятки',inner='Парная сеть, обмен на местах 4–10',
    confident='Парная сеть, единогласное направление поправки',expected='Парная сеть, действие и условная вероятность контакта')
add(211,'profiles',balanced='Группы истории с балансировкой после V209',level='Уровень активности по группам после V209',
    personal='Личная история в нескольких группах',guard='Ограниченная поправка по группам истории',history='LightGBM для нескольких групп истории после V209')
add(212,'control',literal='Повтор V209 без коллизий признака формы')
add(214,'order',between='LightGBM по группам истории между V204 и V206',first='LightGBM по группам истории до V204',
    level='Уровень активности по группам до V206',balanced='Балансировка групп истории до V206')
add(215,'placement',after='Три сети после V209',before='Три сети до V204',parallel='Три сети одновременно с V206',between='Три сети между V204 и V206')
add(216,'sets',average='Семь сетей с общим нормированием после V209',parallel='Семь сетей одновременно с V206',
    agreement='Семь сетей согласны по знаку поправки',pool='Среднее семи нормированных прогнозов после V209',first3='Три сети и два разбиения дня 0')
add(217,'proxy',boost='Три LightGBM для близких публикаций',neural='Три нейросети для близких публикаций',
    average='Среднее трёх моделей близости публикаций',median='Медиана трёх моделей близости публикаций',matched='Модели близости с сохранением числа связей')
add(219,'graph',joint='Близкие и дальние треугольники публикаций',triad='Треугольники близких публикаций',
    remote='Треугольники с публикациями в разные дни',uncoupled='Дальние связи без подтверждения третьим объявлением')
add(220,'boundaries',precision='Округление цены в выдаче и истории',personal='Округление личной медианы',
    market='Только округление цен конкурентов',threshold='Цена чуть выше круглой суммы',lower='Округление на местах 4–10',full='Округление со сменой состава десятки')
add(222,'vote',six='Граф публикаций и голоса шести из семи сетей',seven='Граф публикаций и единогласие семи сетей',
    five='Граф публикаций и голоса пяти из семи сетей',pool='Граф публикаций и среднее семи сетей',without_graph='Голоса шести из семи сетей без графа')
add(223,'measures',union='Цена за единицу памяти и преимущество по количеству',inside='Цена за единицу внутри десятки',
    protected='Цена за единицу на местах 4–10',memory='Цена за гигабайт',pareto='Большее количество при той же или меньшей цене',sticker='Сравнение с медианой цен при разных объёмах')
add(225,'stack',memory='Граф, голоса шести сетей и цена за гигабайт',before='Цена за гигабайт до графа и голосования',
    inside='Цена за гигабайт внутри десятки V222',union='V222 и общее правило количества и цены')
add(228,'rescue',veto='Другие единицы при поддержке одной микромодели',majority='Другие единицы при поддержке двух микромоделей',
    edge='Микромодели проверяют замены в десятке V225',inside='Другие единицы при фиксированном составе десятки V225',
    small='Другие единицы на местах 4–10 V225',protect_memory='Микромодели проверяют только цену за гигабайт')
add(229,'families',tree='Три LightGBM на разбиениях V216',net='Семь сетей с вниманием без остальных моделей',
    blend='LightGBM и сети V216 поровну',pctr='Исходный pCTR без модели',tiny='Только малая сеть V6 на исходных разбиениях')
add(230,'consensus',blend='Голосование по смеси сетей и бустинга',six='Шесть голосов из восьми с бустингом',
    seven='Семь голосов из восьми с бустингом',after='LightGBM на местах 4–10 после V225',alltrees='LightGBM вместо голосования семи сетей')
add(232,'cuts',both='Единогласие трёх семейств на местах 1 и 10',winner='Единогласие за смену лидера',
    cut='Единогласие за замену на границе десятки',contact='Единогласие с дополнительным голосованием за контакт',
    strict='Единогласие семейств и всех отдельных нейросетей',plurality='Два из трёх семейств на местах 1 и 10')
ROWS=BASE+NEW
PICKS=[(219,'graph/joint'),(222,'vote/six'),(223,'measures/memory'),(225,'stack/memory')]
def finish(v):
    before(v)
    p=ROOT/f'results_v{v}/comparison.csv'
    t=pd.read_csv(p,sep=';',decimal=',',encoding='utf-8-sig')
    val=t['Итого дни 0–4']
    for k,path in PICKS:
        name=next(label for ver,key,label in NEW if (ver,key)==(k,path))
        t[f'Δ к V{k}']=val-val[t['Кандидат']==name].item()
    t.to_csv(p,index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
    print(len(t),t.iloc[-1,0])
def gap():
    prev=pd.read_csv(read(209,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    rows=[]
    for v,path,label in NEW:
        trial,key=path.split('/')
        p={211:'gap/vs_v209.csv',212:'gap/vs_v201.csv',214:'gap/vs_v209.csv'}.get(v,trial+'/gap.csv')
        t=pd.read_csv(read(v,p))
        ref='V201' if v==212 else 'V209'
        name=f'V{v} '+key
        q=t[t.model==key]
        assert len(q)==1,(v,key)
        x=q.iloc[0]
        rows.append(['Полная',name,ref,x.n,x.ndcg,x.delta,x.low95,x.high95])
        if v in [211,214,216,219,222,223,225]:
            t=pd.read_csv(read(v,'checks/gap.csv'))
            for x in t[(t.model==key)&(t.scenario=='test_mix')].itertuples():
                rows.append(['Неполная',name,ref,x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/'results_v226/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,226);finish(226);gap()
