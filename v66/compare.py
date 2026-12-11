from v65.compare import MORE,build
ROWS=MORE+[
 (66,'families/pctr','Исходный pCTR'),
 (66,'families/old_lightgbm','Исходный LightGBM'),
 (66,'families/old_neural','Базовая нейросеть'),
 (66,'families/deepsets','DeepSets'),
 (66,'families/pctr_teacher','Нейросеть с обучением на pCTR'),
 (66,'families/sparse','Линейная модель на разреженных признаках'),
 (66,'families/vechistory','LightGBM с векторами и историей'),
 (66,'families/veclambda','LambdaRank с векторами'),
 (66,'families/hard16','Ранжировщик 16 кандидатов'),
 (66,'families/tiny_v6','Микромодель V6 отдельно'),
 (66,'families/boosting','Три бустинга с весами V2 внутри группы'),
 (66,'families/neural','Три нейросети с весами V2 внутри группы'),
 (66,'families/balanced','Поровну бустинги и нейросети'),
 (66,'families/v2_mix','Семь исходных моделей V2')]
if __name__=='__main__':build(ROWS,66)
