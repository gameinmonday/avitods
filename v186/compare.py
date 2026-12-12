"""V183 and its controls on all five days and in a D0-only forecast."""
from v179.compare import ROWS as BASE,extend,read,pd,ROOT,finish as before
CHOSEN='Снижение оценки у копий по общей цене или при наличии более дешёвой копии'
ROWS=BASE+[
 (181,'absent/absent','Сходство с исчезнувшим просмотренным товаром при совпадении дополнительного слова'),
 (181,'absent/exact','Перенос сходства только на товары с совпавшим словом'),
 (181,'absent/context','Перенос сходства по истории без требования общего слова'),
 (182,'pool/average','Голосование V178 после усреднения семи сетей сходства'),
 (182,'pool/short','Голосование V178 после усреднения семи сетей за 48 часов'),
 (182,'pool/fade','Голосование V178 после полусуммы двух средних'),
 (183,'families/copies','Снижение оценки при единой цене всех копий'),
 (183,'families/expensive',CHOSEN),
 (183,'families/older','Сохранение оценки самой свежей копии при единой цене'),
 (184,'both/border','Два голоса за замену из-за дубликатов'),
 (184,'both/veto','Один голос за замену из-за дубликатов'),
 (184,'both/protect','Три голоса за замену из-за дубликатов')]
def finish(v):
    before(v)
    p=ROOT/f'results_v{v}/comparison.csv'
    t=pd.read_csv(p,sep=';',decimal=',',encoding='utf-8-sig')
    val=t['Итого дни 0–4']
    for k,name in [(171,'Сходство за вычетом среднего по восьми контрольным товарам'),(178,'Отмена замены в десятке при единогласном прогнозе потери контактов'),(183,CHOSEN)]:
        t[f'Δ к V{k}']=val-val[t['Кандидат']==name].item()
    t.to_csv(p,index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
def gap():
    prev=pd.read_csv(read(179,'day0-to-day4.csv'),sep=';',decimal=',',encoding='utf-8-sig')
    rows=[]
    t=pd.read_csv(read(183,'gap/paired.csv'),dtype={'scenario':str})
    for x in t[(t.stratum=='all')&t.scenario.isin(['full','test_mix'])&t.reference.isin(['v178','v161','blend99'])].itertuples():
        label='Полная' if x.scenario=='full' else 'Неполная'
        name={'expensive':'V183 две поправки','copies':'V183 общая цена'}[x.model]
        rows.append([label,name,{'v161':'V161','blend99':'99/1','v178':'V178'}[x.reference],x.n,x.ndcg,x.delta,x.low95,x.high95])
    table=pd.concat([pd.DataFrame(rows,columns=prev.columns),prev],ignore_index=True)
    table.to_csv(ROOT/'results_v186/day0-to-day4.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':extend(ROWS,186);finish(186);gap()
