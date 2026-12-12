"""Five-day comparison through V110, with standalone and integrated models in separate rows."""
from v104.compare import ROWS as BASE,build
ROWS=BASE+[
 (105,'history/historical','Публикации в одном пакете на прошлой дате'),
 (105,'history/persist','Публикации в одном пакете на двух прошлых датах'),
 (105,'history/wide','Публикации в одном пакете в прошлом, включая равный возраст'),
 (106,'median/surprise','Совпадение бюджета с распространённой ценой'),
 (106,'median/notch','Точное совпадение бюджета без просмотра'),
 (106,'median/nearby','Цена близка к бюджету, но отличается от него'),
 (106,'median/lower_tail','Предложения намного дешевле бюджета')]
for i,name,family in [(107,'нормировкой по выдаче','slate'),(108,'18 признаками','behavior'),(109,'обеими доработками','combined')]:
    ROWS.append((i,f'individual/tiny{i}',f'Отдельная микросеть с {name}'))
    if i!=109:ROWS.extend([(i,'individual/joint',f'Среднее V85 и V{i} без ансамбля'),(i,f'individual/action{i}',f'Вероятность действия V{i} без ансамбля')])
    else:ROWS.append((109,'individual/mean_four','Среднее V85, V107, V108 и V109 без ансамбля'))
    ROWS.extend([(i,f'{family}/paired',f'Парное изменение V{i} относительно V85 в смеси'),
                 (i,f'{family}/veto',f'Отмена перестановки у десятого места по прогнозу V{i}'),
                 (i,f'{family}/blend',f'Замена 1% исходной микромодели на V{i}')])
ROWS.extend([
 (110,'decide/tie','Четыре сети при равном числе голосов'),
 (110,'decide/rescue','Согласие четырёх сетей при сомнении V6'),
 (110,'decide/oppose','Отмена перестановки четырьмя сетями'),
 (110,'decide/blend','Среднее четырёх микросетей в смеси 1%')])
if __name__=='__main__':build(ROWS,110)
