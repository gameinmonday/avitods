"""Neural and tree ranking experiments, five days and the D0→4 check."""
from v257.compare import ROOT,pd,ROWS as BASE,extend,read,finish as before
NEW=[]
def add(v,folder,**names):
    NEW.extend((v,folder+'/'+k,title) for k,title in names.items())
add(239,'transfer',joint='Три задачи микросети и проверка выбора действия',control='Две задачи без повторных просмотров',
    affirm='Проверка условного контакта микросетью',decisive='Самостоятельное решение микросети о перестановке')
add(254,'stability',raw='Три исходные сети с вниманием',uniform='Приведение pCTR к общей шкале во всех выдачах',
    augment='Две шкалы на обучении и общая на прогнозе',natural='Две шкалы на обучении и исходная на прогнозе',
    both='Средний прогноз по двум шкалам pCTR',fixed='Голосование по исходной шкале pCTR',
    warped='Голосование по общей шкале pCTR',random='Голосование с двумя шкалами pCTR',
    contrast='Отклонение от прогноза по исходной шкале',agree='Единогласие шести сетей с учётом сдвига pCTR',
    transfer='Обучение на общей шкале, прогноз на исходной',tail='Две шкалы с полной пересортировкой')
add(255,'order',repeated='Локальный рынок подтверждает низкую цену',
    pinned='Локальный рынок без смены лидера',high_market='Подтверждённая скидка на более дорогом рынке',
    index='Поправка по локальному ценовому индексу',active='Низкая цена и высокий pCTR на локальном рынке')
add(255,'clusters/order',isolated='Отдельная локация при известном индексе',nearby='Соседние рынки по общим объявлениям',
    persistent='Преимущество на устойчивом рынке',durable='Согласие локального и группового индексов',
    cluster='Индекс группы локаций по ассортименту')
add(255,'counter/order',undo='Отмена исходной скидки по локальной цене',premium='Отмена скидки на дорогом рынке',
    covered='Отмена скидки при достаточном местном архиве',triple='Отмена скидки по трём архивам')
add(256,'frozen',ranking='Три сети с обрывом градиента по тексту',action='Ожидаемый вес действия после обрыва градиента',
    detached='Среднее трёх сетей на местах 4–10',votes='Два голоса сетей с обрывом градиента',
    value='Голосование по весу действия после обрыва градиента',all='Единогласие сетей с обрывом градиента',
    student='Поправка по отклонению pCTR после обрыва градиента',level='Голосование по восстановленному pCTR',
    odds='Разность двух выходов после обрыва градиента',spread='Голосование с фильтром разброса pCTR')
add(258,'entry',withdraw='Отзыв бонуса за вход в тройку',cap='Ограничение перехода с четвёртого места и ниже',
    broad='Выбор второй и третьей позиций без бонусов',review='Проверка перехода в тройку по прогнозу контакта')
add(261,'attend',separate='Три сети с восстановлением цены, возраста и pCTR',
    action='Ожидаемый вес по трём сетям с восстановлением цены',votes='Голосование сетей с восстановлением цены',
    value='Голосование по ожидаемому весу с восстановлением цены',all='Единогласие сетей с восстановлением цены',
    local='Перестановки без слоя внимания к соседям',increment='Перестановки по эффекту внимания к соседям',
    context='Пять голосов из шести по рангу и контакту',early='Учёт сетей на местах 2–10',
    free='Сети с восстановлением цены и пересортировкой',fixed='Среднее трёх сетей с восстановлением цены на местах 4–10')
add(262,'controls',detached='Один запуск V260 с обрывом градиента',joint='Один запуск V260 с общим градиентом',
    partial='V260 с 5% градиента для содержания',plain='V260 без признаков содержания',
    full='V260 без сокрытия просмотров при обучении',
    with_detached='V248 и один запуск V260 с обрывом градиента',with_joint='V248 и совместный градиент V260',
    with_partial='V248 и частичный градиент V260',with_plain='V248 и V260 без содержания',
    with_full='V248 и V260 с полной историей')
add(263,'stack',joint='Проверка входа в тройку и две шкалы pCTR',
    unanimous='Проверка входа в тройку и единогласие по двум шкалам',
    direct='Две шкалы и проверка контакта на местах 4–10',reviewed='Два голоса за контакт на обоих этапах',
    allow='Две шкалы pCTR и защита контактов на двух этапах')
add(265,'families',xgb='Три XGBoost с линейным весом NDCG',cat='Три CatBoost с QuerySoftMax',
    lgb='Три LightGBM с LambdaRank',trees='Три семейства бустинга на двух шкалах pCTR',
    network='Внимание по двум шкалам pCTR после нормировки внутри выдачи',
    equal='Три бустинга и нейросети поровну',weighted='Равный вес каждого бустинга и сетей',
    median='Медиана трёх бустингов и нейросетей',xg_vote='Перестановки V248 по XGBoost',
    cat_vote='Перестановки V248 по CatBoost',lgb_vote='Перестановки V248 по LightGBM',
    tree_vote='Перестановки V248 по трём бустингам',net_vote='Контрольные перестановки V248 по сетям',
    equal_vote='Перестановки V248 по согласию бустингов и сетей',quorum='Три голоса из четырёх за перестановку',
    common='Четыре голоса из четырёх за перестановку')
add(267,'team',teacher='Проверка контакта и прогнозы содержания V260',
    open='Проверка тройки и голосование трёх сетей V260',
    joint='Четыре голоса из шести и защита контактов',strict='Пять голосов из шести и защита контактов',
    pooled='Среднее каждой пары сетей с защитой контактов',casual='Четыре голоса из шести на местах 4–10',
    both='Последовательное голосование двух семейств',residual='Разница оценок сетей содержания и шкал pCTR')
ROWS=BASE+NEW
PICKS=[(254,'stability/random'),(258,'entry/review'),(261,'attend/votes'),(263,'stack/allow'),(267,'team/open')]
def finish(v):
    before(v)
    p=ROOT/f'results_v{v}/comparison.csv'
    t=pd.read_csv(p,sep=';',decimal=',',encoding='utf-8-sig')
    val=t['Итого дни 0–4']
    for k,path in PICKS:
        name=next(label for ver,key,label in NEW if (ver,key)==(k,path))
        t[f'Δ к V{k}']=val-val[(t['Раунд']==f'V{k}')&(t['Кандидат']==name)].item()
    t.to_csv(p,index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
    print(len(t),t.iloc[-1,0])


def gap():
    prev=pd.read_csv(read(257,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    rows=[]
    for v,path,label in NEW:
        trial,key=path.rsplit('/',1)
        files=[('Полная',trial+'/gap.csv')]
        if v in [239,254,255,258,261,263,267]:
            files.append(('Неполная',trial.rsplit('/',1)[0]+'/checks/gap.csv' if '/' in trial else 'checks/gap.csv'))
        for typ,p in files:
            try:
                f=read(v,p)
                t=pd.read_csv(f)
            except (FileNotFoundError,StopIteration):
                if typ=='Полная': raise
                continue
            t=t[t.model==key]
            if typ=='Неполная':
                t=t[t.scenario=='test_mix']
                if not len(t):continue
            assert len(t)==1,(v,key)
            ref=next(k for k in ['v225','v248','v240'] if k in t.columns)
            x=t.iloc[0]
            assert abs(x.ndcg-x[ref]-x.delta)<1.e-12
            rows.append([typ,f'V{v} '+key,ref.upper(),x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/'results_v273/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
    print('gap',len(table))
if __name__=='__main__':extend(ROWS,273);finish(273);gap()
