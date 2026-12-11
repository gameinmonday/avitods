from v38.compare import MORE,table
ADDITIONS=MORE+[
 (39,'rewrite/unchanged','Усиление штрафа при повторе того же запроса'),
 (39,'rewrite/rewrite','Уточнения и штраф при повторе'),
 (39,'rewrite/retain','Сохранённые уточнения предыдущего запроса')]
if __name__=='__main__':table(ADDITIONS,39)
