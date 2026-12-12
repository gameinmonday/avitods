"""Add the V150 comparisons and the two text signals separately."""
from v147.compare import ROWS as BASE,extend,read,pd,ROOT,finish as score146
CHOSEN='V150 с арендой и упоминанием модели после предлога'
ROWS=BASE+[
 (148,'rental/cheap','Штраф за дешёвый прокат при обычном запросе'),
 (148,'rental/minority','Штраф за прокат без порога цены'),
 (148,'rental/intent','Дешёвый прокат и явный запрос аренды'),
 (149,'opaque/model','Назначение по названию с цифрой'),
 (149,'opaque/all_names','Назначение по названию без словарного разбора'),
 (149,'opaque/strong','Название без словарного разбора после уточняющего предлога'),
 (150,'combination/both',CHOSEN),
 (150,'combination/rental','V146 и явное намерение арендовать'),
 (150,'combination/cheap','V146 и предложение дешёвого проката')]
def finish(v):
    score146(v)
    p=ROOT/f'results_v{v}/comparison.csv'
    t=pd.read_csv(p,sep=';',decimal=',',encoding='utf-8-sig')
    val=t['Итого дни 0–4']
    t['Δ к V150']=val-val[t['Кандидат']==CHOSEN].item()
    t.to_csv(p,index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
def gap():
    prev=pd.read_csv(read(147,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    alt=pd.read_csv(read(150,'gap/paired.csv'),dtype={'scenario':str})
    rows=[]
    for x in alt[alt.stratum=='all'].itertuples():
        if x.scenario not in ['full','test_mix']:continue
        label='Полная' if x.scenario=='full' else 'Неполная'
        name={'both':'V150','rental':'V146 и аренда','strong':'V146 и упоминание модели'}[x.model]
        rows.append([label,name,{'v109':'V109','v146':'V146','blend99':'99/1','v142':'V142'}[x.reference],x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/'results_v150/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,150);finish(150);gap()
