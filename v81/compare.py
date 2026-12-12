from v80.compare import ROWS,make
ADDED=ROWS+[
 (81,'window/last_day','Цена просмотра за последние 24 часа'),
 (81,'window/two_days','Цена просмотра за последние 48 часов'),
 (81,'window/smooth','Плавное уменьшение веса просмотра вдвое за сутки')]
if __name__=='__main__':make(ADDED,81)
