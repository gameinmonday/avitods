from v57.compare import MORE,make
ROWS=MORE+[
 (58,'reach/reach','Предпочтение прошлой локации'),
 (58,'reach/elsewhere','Штраф за показы в других локациях'),
 (58,'reach/local','Бонус за прошлый показ в той же локации'),
 (59,'rediscovery/available','Товар уже встречался в поиске'),
 (59,'rediscovery/reverse','Обратный знак штрафа за другие локации'),
 (59,'rediscovery/affordable','Товар встречался раньше, с учётом цены')]
if __name__=='__main__':make(ROWS,59)
