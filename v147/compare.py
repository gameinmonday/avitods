"""Compare bounded and unconstrained grammar estimates, including labelled retrospective checks."""
from v142.compare import ROWS as BASE,extend,read,pd,ROOT,finish as score142
CHOSEN='V146 с разными штрафами по типу предлога'
ROWS=BASE+[
 (143,'shift/intent','История категории при сохранении и смене запроса'),
 (143,'shift/focused','Повтор при устойчивом интересе к категории'),
 (143,'shift/loyalty','Сохранение категории при новом запросе'),
 (144,'wheels/fit','Проверка размеров шин и дисков'),
 (144,'wheels/conflict','Только штраф за несовместимый размер'),
 (144,'wheels/exact','Только бонус за точные размеры'),
 (144,'wheels/combined','V142 с проверкой размеров колёс'),
 (145,'condition/match','Совпадение условий передачи товара'),
 (145,'condition/condition','Запрос на новое, подержанное или неисправное'),
 (145,'condition/free','Передача в дар'),
 (146,'calibration/purpose','Обучаемый штраф для предлогов назначения'),
 (146,'calibration/separate',CHOSEN),
 (146,'calibration/all_items','Обучение штрафа на всей выдаче'),
 (147,'strength/expanded','Ослабление обоих ограничений V146'),
 (147,'strength/primary_only','Ослабление одного ограничения V146'),
 (147,'strength/constant','Ретроспективная проверка финальных штрафов V146')]
def finish(v):
    score142(v)
    p=ROOT/f'results_v{v}/comparison.csv'
    t=pd.read_csv(p,sep=';',decimal=',',encoding='utf-8-sig')
    val=t['Итого дни 0–4']
    t['Δ к V146']=val-val[t['Кандидат']==CHOSEN].item()
    t.to_csv(p,index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
def gap():
    prev=pd.read_csv(read(142,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    alt=pd.read_csv(read(146,'gap/paired.csv'),dtype={'scenario':str})
    rows=[]
    for x in alt[alt.stratum=='all'].itertuples():
        if x.scenario not in ['full','test_mix']:continue
        label='Полная' if x.scenario=='full' else 'Неполная'
        name={'separate':'V146 по дню 0','fixed_retrospective':'V146 ретроспективно'}[x.model]
        rows.append([label,name,{'v109':'V109','v118':'V118','blend99':'99/1','v142':'V142'}[x.reference],x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/'results_v147/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,147);finish(147);gap()
