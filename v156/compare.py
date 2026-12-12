"""Include the contextual correction, quantity, samples and edited offers."""
from v150.compare import ROWS as BASE,extend,read,pd,ROOT,finish
ROWS=BASE+[
 (151,'accessory/context','Микросеть для зависимых упоминаний'),
 (151,'accessory/linear','Линейная поправка для зависимых упоминаний'),
 (151,'accessory/narrow','Микросеть только для родительного падежа'),
 (152,'protect/podium','V151 с сохранением первой тройки V150'),
 (152,'protect/preserve9','V151 с сохранением первых девяти V150'),
 (152,'protect/winner','V151 с сохранением первого места V150'),
 (153,'quantity/quantity','Количество, наборы и поштучная цена'),
 (153,'quantity/match','Бонус за совпадение объёма покупки'),
 (153,'quantity/penalty','Штраф за расхождение по количеству или низкую поштучную цену'),
 (154,'authentic/selective','Недорогие реплики, упаковки и пробники'),
 (154,'authentic/explicit','Только при явном запросе оригинала'),
 (154,'authentic/all_mentions','Все упоминания реплик, упаковок и пробников'),
 (155,'refresh/revision','Редактирование заголовка объявления'),
 (155,'refresh/simultaneous','Изменились и заголовок, и цена'),
 (155,'refresh/markdown','Бонус за снижение цены при прежнем заголовке'),
 (156,'reprice/reduce','Штраф за снижение цены и отдельный штраф за смену цены и заголовка'),
 (156,'reprice/edit','Штраф за снижение цены при прежнем заголовке'),
 (156,'reprice/price','Штраф за любое изменение цены')]
if __name__=='__main__':extend(ROWS,156);finish(156)
