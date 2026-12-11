"""Extend the five-day table; convert alternate V31/V32 reports to the common score layout."""
from v30.compare import ADDED,build,load,ROOT
from v19.bench import write
MORE=ADDED+[
 (31,'normalized/intent','Слова прошлого запроса и цены похожих товаров'),
 (31,'normalized/peer','Цена у объявлений с общим уточнением'),
 (31,'normalized/earlier','Слова из более раннего связанного запроса'),
 (32,'normalized/budget_only','Изменение цены относительно бюджета'),
 (32,'normalized/conditional_history','История объявления с тем же запросом'),
 (33,'exposure/exposure','Скор в прошлой похожей выдаче'),
 (33,'exposure/percentile','Место по pCTR в прошлой выдаче'),
 (33,'exposure/matched_change','Изменение pCTR при почти полном повторе'),
 (34,'style/style','Размер и пол из запроса и заголовка'),
 (34,'style/sizes','Размер с учётом типа товара'),
 (34,'style/gender','Пол в описании одежды и обуви'),
 (34,'style/literal','Числа без учёта типа товара'),
 (35,'slope/slope','Связь цены с pCTR по остальным объявлениям'),
 (35,'slope/inclusive','Связь цены с pCTR по всей выдаче'),
 (35,'slope/strong','Сильная связь цены с pCTR'),
 (36,'adaptive/adaptive','Сеть с 203 параметрами для трёх сигналов'),
 (36,'adaptive/constant','Три постоянных множителя'),
 (37,'memory/memory','Учёт повтора до перезагрузки'),
 (37,'memory/all_links','Учёт цепочек повторов'),
 (37,'memory/multiple','Дополнительный штраф за несколько повторов'),
 (38,'groups/category','История и совпадение логической категории'),
 (38,'groups/engagement','Активность в логической категории'),
 (38,'groups/coherence','Похожесть товаров одной логической категории')]
def prepare():
    a=load(31,'intent/paired')
    for k,v in a.items():write(ROOT/f'results_v31/normalized/{k}.json',{'days':{d:dict(n=r['n'],candidate=r['candidate']) for d,r in v['days'].items()}})
    b=load(32,'history/report')['summaries']
    for k in ['budget_only','conditional_history']:
        write(ROOT/f'results_v32/normalized/{k}.json',{'days':{str(i):dict(n=b[f'day{i}']['n'],candidate=b[f'day{i}'][k]['ndcg']) for i in range(5)}})
def table(more=MORE,version=38):
    prepare()
    build(more,version)
if __name__=='__main__':table()
