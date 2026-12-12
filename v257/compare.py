"""Five-day and strict time-gap metrics. Keep every distinct ranking recipe."""
from v226.compare import ROOT,pd,ROWS as BASE,extend,read,finish as before
NEW=[]
def add(v,folder,**names):
    NEW.extend((v,folder+'/'+k,title) for k,title in names.items())
add(235,'roles',local='Отдельные роли памяти и совпадение устройства',penalty='Только штраф за дорогой аналог устройства',
    merge='Повторная премия за преимущество по памяти',agreed='Поправка для совпавшей модели',
    middle='Локальная цена устройства на местах 4–10',common='Два или больше дешёвых аналога',
    merge_middle='Цена и преимущество по памяти на местах 4–10')
add(236,'order',stable='Ограничение перестановок после тройки',cost='Штраф без перестановки после тройки',
    set_only='Только замена в составе десятки по локальной цене',leader='Лидер и состав десятки по цене',
    extra='Замена при двойном поощрении за память',rescue='Разрешение сдвигов после тройки по прогнозу контакта',
    majority='Два голоса за сдвиги после тройки',review='Ограничение по контакту после первого места')
add(237,'exchange',mean='Ожидаемая выгода обмена соседей',credible='Обмен с половиной поправки за неопределённость',
    strict='Обмен с полной поправкой за неопределённость',residual='Обмен с вычетом прежней оценки')
add(238,'slate',unanimous='Общий выбор открытий и контактов с тремя голосами',
    posterior='Общий выбор действий с порогом уверенности',promote='Выбор действий с положительными поправками',
    corroborated='Согласованное направление выбора действия и контакта',mark='Только вероятность контакта при действии')
add(240,'order',demand='Цена по архиву похожих объявлений при высоком pCTR',bargain='Бонус за низкую цену относительно архива',
    rich='Штраф за высокую цену относительно архива',discount='Сильная скидка относительно архива')
add(241,'guard',direct='Защита контактов в блоках V240',double='Двойная защита контактов V240',
    conditional='Защита по условной вероятности контакта',majority='Большинство прогнозов против перестановки V240')
add(242,'order',shrink='Сглаживание по разбиениям архива',firm='Устойчивое ценовое преимущество в архиве',
    mean='Среднее по подвыборкам объявлений',strict='Строгое согласие частей архива')
add(244,'intent',joint='Четыре намерения, три сети и два голоса',free='Свободное добавление прогноза намерения',
    inside='Прогноз намерения внутри десятки',probability='Ожидаемый вес по трём сетям намерения',
    unanimous='Единогласие трёх сетей намерения',surprise='Неожиданно высокий pCTR по тексту и цене',
    penalty='Отрицательная поправка за неожиданно высокий pCTR',typical='Прогноз положения по pCTR без истории',
    stable='Сюрприз по pCTR при небольшом разбросе',replace='Три сети намерения отдельно',
    single_head='Три сети намерения отдельно по вероятностям действий')
add(245,'ablation',joint='Одна сеть, четыре намерения и восстановление pCTR',
    single='Одна сеть и одно намерение',no_teacher='Одна сеть без задачи восстановления pCTR',
    stop='Одна сеть с обрывом градиента на признаках содержания',
    with_joint='Три задачи сети на местах 4–10',with_single='Одно намерение на местах 4–10',
    with_no_teacher='Без восстановления pCTR на местах 4–10',with_stop='Обрыв градиента на местах 4–10')
add(246,'regime',low='Редкие низкие pCTR при преобладании высоких',inside='Редкие pCTR внутри десятки',
    cut='Редкие pCTR на местах 9–12',mixed='Низкий pCTR в выдаче с большинством высоких',
    minority='Меньшая группа при разрыве pCTR',front='Верхняя граница группы близких pCTR')
add(248,'stack',local='Архив и локальная поправка по модели',before='Локальная поправка перед архивом',
    together='Общий сигнал локальной и архивной цены',merge='Архив и дополнительная премия за память',
    penalty='Архив и штраф за дорогой аналог устройства',conflict='Локальная цена при отсутствии сигнала архива',
    inner='Штраф и бонус после третьего места V240',minority='Архив, локальная цена и низкий pCTR в меньшинстве')
add(249,'reverse',rebound='Возврат утраченного места по pCTR среди общих объявлений',
    inside='Возврат места среди общих объявлений на местах 4–10',
    shared='Сравнение среди трёх и более общих объявлений',both='Частичный возврат старого порядка в обе стороны',
    strong='Возврат с учётом числа общих показов',same_query='Общий набор по тому же запросу',
    innovation='Отклонение от ожидаемого pCTR среди общих объявлений')
add(251,'stack',majority='Два голоса V6 за перестановки V248 после тройки',
    double='Две проверки контактов на ценовых шагах V248')
ROWS=BASE+NEW
PICKS=[(235,'roles/penalty'),(238,'slate/posterior'),(240,'order/demand'),(248,'stack/penalty')]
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
    prev=pd.read_csv(read(226,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    rows=[]
    for v,path,label in NEW:
        trial,key=path.split('/')
        files=[('Полная',trial+'/gap.csv')]
        if v in [235,236,237,238,240,241,242,248,251]:
            files.append(('Неполная','checks/gap.csv'))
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
    table.to_csv(ROOT/'results_v257/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
    print('gap',len(table))
if __name__=='__main__':extend(ROWS,257);finish(257);gap()
