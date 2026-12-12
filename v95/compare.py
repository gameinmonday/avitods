from v94.compare import MORE,tabulate
ROWS=MORE+[
 (95,'paired/paired','Среднее двух парных изменений от группировки по цене'),
 (95,'paired/independent','Изменение от группировки во втором запуске'),
 (95,'paired/vote','Парное изменение только в голосе DeepSets')]
if __name__=='__main__':tabulate(ROWS,95)
