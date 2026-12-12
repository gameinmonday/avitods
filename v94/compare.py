from v89.compare import tabulate,ROWS
MORE=ROWS+[
 (90,'utility/price_net','DeepSets с ценой и нормированным вкладом'),
 (90,'utility/peer','DeepSets V90 пополам с исходной сетью'),
 (90,'utility/replace','DeepSets V90 в ансамбле'),
 (90,'utility/ballot','Голос DeepSets V90 без изменения скоров'),
 (91,'budget/budget','DeepSets V89 при известной истории цены категории'),
 (91,'budget/missing','DeepSets V89 при нехватке истории цены'),
 (91,'budget/variety','DeepSets V89 при наличии разных ценовых групп'),
 (92,'replicate/matched_old','Повтор DeepSets с тремя новыми начальными состояниями'),
 (92,'replicate/matched_price','Повтор DeepSets V89 с тремя новыми начальными состояниями'),
 (92,'replicate/bag','Новые DeepSets с ценой и старые без цены'),
 (92,'replicate/control','Шесть исходных DeepSets'),
 (92,'replicate/twelve','Двенадцать DeepSets с разными группами'),
 (93,'propensity/propensity','Смесь V89 при высокой вероятности контакта'),
 (93,'propensity/full','Замена на V89 при высокой вероятности контакта'),
 (93,'propensity/auxiliary','Смесь V90 при высокой вероятности контакта'),
 (94,'word_pool/word_net','DeepSets с группировкой по дополнительным словам'),
 (94,'word_pool/peer','Смесь DeepSets V94 и исходной сети'),
 (94,'word_pool/replace','DeepSets V94 в ансамбле'),
 (94,'word_pool/ballot','Голос DeepSets V94 без изменения скоров')]
if __name__=='__main__':tabulate(MORE,94)
