from v66.compare import ROWS,build
ADDED=ROWS+[
 (67,'bag/majority','Согласие двух из трёх микромоделей'),
 (67,'bag/mean','Усреднение трёх сетей в смеси и у границы'),
 (67,'bag/unanimous','Единогласное решение трёх сетей'),
 (67,'bag/second_seed','Замена микромодели на вторую'),
 (67,'bag/third_seed','Замена микромодели на третью'),
 (67,'bag/mean_cutoff','Среднее трёх сетей только у границы топ-10'),
 (68,'leave_out/without_old_lightgbm','Без исходного LightGBM в смеси'),
 (68,'leave_out/without_old_neural','Без базовой сети в смеси'),
 (68,'leave_out/without_deepsets','Без DeepSets в смеси'),
 (68,'leave_out/without_pctr_teacher','Без нейросети с обучением на pCTR в смеси'),
 (68,'leave_out/without_sparse','Без разреженной линейной модели в смеси'),
 (68,'leave_out/without_vechistory','Без LightGBM с историей в смеси'),
 (68,'leave_out/without_veclambda','Без LambdaRank с векторами в смеси'),
 (68,'leave_out/without_hard16','Без скора ранжировщика топ-16 в смеси')]
if __name__=='__main__':build(ADDED,68)
