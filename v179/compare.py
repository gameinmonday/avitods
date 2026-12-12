"""Include the V178 votes and both embargo scenarios."""
from v177.compare import ROWS as BASE,extend,read,pd,ROOT,finish
ROWS=BASE+[
 (178,'edge/border','Замена в первой десятке при согласии двух сетей'),
 (178,'edge/veto','Отмена замены в десятке при единогласном прогнозе потери контактов'),
 (178,'edge/protect','Замена в первой десятке при согласии трёх сетей')]
def gap():
    prev=pd.read_csv(read(177,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    rows=[]
    t=pd.read_csv(read(178,'gap/paired.csv'),dtype={'scenario':str})
    for x in t[(t.stratum=='all')&t.scenario.isin(['full','test_mix'])&t.reference.isin(['v161','v150','blend99'])].itertuples():
        label='Полная' if x.scenario=='full' else 'Неполная'
        name={'border':'V178 два голоса','veto':'V178 один голос','protect':'V178 три голоса'}[x.model]
        rows.append([label,name,{'v161':'V161','blend99':'99/1','v150':'V150'}[x.reference],x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/'results_v179/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,179);finish(179);gap()
