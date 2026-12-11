from v68.compare import ADDED,build
EXTENDED=ADDED+[
 (70,'consensus/log_pool','Среднее геометрическое двух вероятностей'),
 (70,'consensus/median','Медиана трёх прогнозов'),
 (70,'consensus/lower','Среднее за вычетом стандартного отклонения')]
if __name__=='__main__':build(EXTENDED,70)
