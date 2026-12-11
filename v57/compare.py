from v51.compare import AFTER,make
MORE=AFTER+[
 (52,'stability/stable','Число прошлых дат с совпадением заголовков'),
 (52,'stability/daily_average','Среднее по однодневным архивам'),
 (52,'stability/oldest','Самый ранний архив'),
 (53,'replacement/replacement','Сравнение дат публикации у копий'),
 (53,'replacement/newer','Бонус новым копиям'),
 (53,'replacement/older','Штраф старым копиям'),
 (54,'context/modifier_lift','pCTR соседей по словам с поправкой на прогноз сети'),
 (54,'context/peer_only','pCTR соседей без поправки'),
 (54,'context/corroborated','pCTR двух и более похожих соседей'),
 (55,'conversion/conversion','Бустинг для контактов с весом 1/IDCG'),
 (55,'conversion/conversion_plain','Бустинг для контактов с равными весами'),
 (56,'visibility/visibility','Видимость объявления в прошлой выдаче'),
 (56,'visibility/reload','Видимость при повторе почти всей выдачи'),
 (56,'visibility/partial','Видимость при частичном повторе'),
 (57,'boundary/relocate','Перенос перестановки на последний шаг'),
 (57,'boundary/remove_swap','Без перестановки у границы топ-10'),
 (57,'boundary/second_pass','Второй проход по границе топ-10')]
if __name__=='__main__':make(MORE,57)
