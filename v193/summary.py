"""Rebuild the V191–V193 comparison from aggregate results only."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def read(n,name):
    f=ROOT/f'results_v{n}'/name
    if not f.exists():f=ROOT/f'v{n}/reference'/name
    return pd.read_csv(f)
def main():
    rows=[]
    for n,key,dst in [(191,'value','gap'),(192,'pairs','gap'),(193,'interior','gap'),(193,'consensus','consensus_gap')]:
        table=read(n,key+'/vs_v183.csv')
        act=read(n,key+'/actions_vs_v183.csv').drop(columns='day').groupby('name').sum()
        gap=read(n,dst+'/full.csv').set_index('model')
        for k,f in table.groupby('model',sort=False):
            u=f.set_index('period')
            x=act.loc[k]
            d={i:u.loc[i,'delta'] for i in ['0','1','2','3','4','early','late','all']}
            assert abs((x.weighted_opens+x.weighted_contacts)/x.n-d['all'])<2e-14
            f3=int((u.loc[[f'd3_{i}' for i in range(5)],'delta']>1e-14).sum())
            check=[i for i in ['early','3','4','late','all'] if d[i]<=0]
            if f3<3:check.append('folds')
            if x.weighted_contacts<=0:check.append('contact')
            if gap.loc[k,'delta']<=0:check.append('gap')
            for split in ['all','late']:
                if u.loc[split,'weighted_delta']<=0:check.append('weighted_'+split)
            rows.append(dict(version=n,trial=key,model=k,ndcg=u.loc['all','candidate'],**d,
                weighted=u.loc['all','weighted_delta'],weighted_late=u.loc['late','weighted_delta'],
                opens=x.weighted_opens/x.n,contacts=x.weighted_contacts/x.n,folds=f3,gap=gap.loc[k,'delta'],
                low95=u.loc['all','low95'],high95=u.loc['all','high95'],reject=' '.join(check)))
    dst=ROOT/'results_v193'
    dst.mkdir(parents=True,exist_ok=True)
    t=pd.DataFrame(rows)
    t.to_csv(dst/'summary.csv',index=False)
    m=t.drop(columns=['version','trial','ndcg','reject']).set_index('model')
    print((m.drop(columns=['folds'])*1e6).round(1).join(m.folds).to_string())
if __name__=='__main__':main()
