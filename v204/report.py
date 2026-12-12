"""One row per fixed V204 variant. Deltas are paired against V201."""
from v204.catalog import OUT,NAMES
import pandas as pd
def summary():
    table=pd.read_csv(OUT/'vs_v201.csv')
    gap=pd.read_csv(OUT.parent/'gap/vs_v201.csv').set_index('model')
    rows=[]
    for k in NAMES:
        a=table[table.model==k].set_index('period')
        r=a.loc['all']
        d=dict(key='catalog/'+k,ndcg=r.candidate,delta=r.delta,low95=r.low95,high95=r.high95,
             late_delta=a.at['late','delta'],weighted=r.weighted_delta,weighted_late=a.at['late','weighted_delta'],
             contacts_delta=r.contacts_delta,contacts_late=a.at['late','contacts_delta'],contact_slates=a.at['contacts','delta'],
             gap=gap.at[k,'delta'],gap_contacts=gap.at[k,'contact_delta'],
             d3_parts=int((a.loc[[f'd3_{i}' for i in range(5)],'delta']>0).sum()))
        for i in range(5):
            d[f'd{i}']=a.at[str(i),'candidate']
            d[f'd{i}_delta']=a.at[str(i),'delta']
        if k=='directed':
            for key in ['gap','d3','d4','late']:
                frame=pd.read_csv(OUT.parent/f'checks/{key}.csv').set_index('scenario')
                reps=pd.read_csv(OUT.parent/f'checks/{key}_masks.csv')
                assert len(reps)==12
                assert abs(frame.at['full','delta']-(d['gap'] if key=='gap' else d[key+'_delta']))<1e-14
                d[f'{key}_mix']=frame.at['test_mix','delta']
                d[f'{key}_mix_contacts']=frame.at['test_mix','contact_delta']
                d[f'{key}_mix_positive']=int((reps.delta>0).sum())
        rows.append(d)
    f=pd.DataFrame(rows)
    f.to_csv(OUT.parent/'summary.csv',index=False)
    print(f.iloc[0].to_string())
if __name__=='__main__':summary()
