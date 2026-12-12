"""Append Russian prepositional case and a combination with V118."""
from v139.compare import ROWS as BASE,extend,read,pd,ROOT
ROWS=BASE+[
 (140,'preposition/purpose','Предлог назначения и совместимый падеж'),
 (140,'preposition/licensed','Любой предлог с совместимым падежом'),
 (140,'preposition/phrase','Предлог назначения и согласование слов'),
 (141,'specificity/short','Предлог при коротком запросе'),
 (141,'specificity/single','Предлог при запросе из одного слова'),
 (141,'specificity/detail','Предлог при подробном запросе'),
 (142,'combined/licensed','V118 и любой предлог с совместимым падежом'),
 (142,'combined/strict','V118 и любой предлог из V134'),
 (142,'combined/purpose','V118 и предлог назначения с совместимым падежом')]
def gap():
    prev=pd.read_csv(read(139,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    alt=pd.read_csv(read(142,'gap/paired.csv'),dtype={'scenario':str})
    rows=[]
    for x in alt[alt.stratum=='all'].itertuples():
        if x.scenario not in ['full','test_mix']:continue
        label='Полная' if x.scenario=='full' else 'Неполная'
        rows.append([label,f'V142 {x.model}',{'v109':'V109','v118':'V118','blend99':'99/1'}[x.reference],x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/'results_v142/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
def finish(v):
    p=ROOT/f'results_v{v}/comparison.csv'
    table=pd.read_csv(p,sep=';',decimal=',',encoding='utf-8-sig')
    values=table['Итого дни 0–4']
    baseline=values[table['Кандидат']==ROWS[-1][2]].item()
    table['Δ к V142']=values-baseline
    table.to_csv(p,index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,142);finish(142);gap()
