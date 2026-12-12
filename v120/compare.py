"""Add consensus, two-hop return history and teacher-student controls."""
from v116.compare import ROWS as BASE,extend
ROWS=BASE+[
 (117,'support/independent','Согласие двух из пяти групп поправок'),
 (117,'support/pair_only','Согласие парной поправки и остальных признаков'),
 (117,'support/interests','Согласие групп предложения, интересов и повторов'),
 (118,'chain/chain','Повторы после двух предыдущих выдач'),
 (118,'chain/intermittent','Возврат объявления после пропуска одной выдачи'),
 (118,'chain/consecutive','Непрерывный повтор при известной цепочке выдач'),
 (119,'pair/joint','Отмена только при согласии V109 и V113'),
 (119,'pair/geometric','Геометрическое среднее V109 и V113'),
 (119,'pair/strong','Решение V113 при двукратном перевесе логарифма отношения'),
 (120,'student/student','Микросеть, обученная у семи моделей с дня 1'),
 (120,'student/veto','Проверка десятого места микросетью V120'),
 (120,'student/joint','Геометрическое среднее V109 и V120'),
 (120,'student/blend','Один процент V120 с сохранением проверки V109')]
if __name__=='__main__':extend(ROWS,120)
