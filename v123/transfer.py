"""Apply the paired distillation increment only to close, contested neighbors of the V109 rank."""
import json
from unittest.mock import patch
from v105.history import anchor,ROOT,np,pd,run,write
from v109.verify import forecasts,heads,swap,OUT as V109
from v120.train import OUT as V120
from v111 import contacts
from v27.uncertainty import ci
from v79.stress import original
from evaluate import standardize_by_query

OUT=ROOT/'results_v123/transfer'
NAMES=['split','wider','global_delta']
SPEC=dict(primary='split',anchor='V109 veto',weight=.01,
    effect='Add 0.01 times the within-query standardized utility difference z(V120)-z(V109) to the final V109 score. Do not replace V6 or the V109 veto. D0 fixed.',
    rule='Compare adjacent pairs from (1,2) through (10,11) in original V109 order. Exchange original scores if the corrected score strictly favors the challenger and the seven teacher components divide 3:4 in either direction. No ties in final scores or teacher votes. Visit top down, skip previously moved items.',
    controls='Wider also accepts 2:5. Global applies the same correction to every item without restricting to disjoint pairs or vote counts.',
    gate='D0 frozen, D1-2 combined positive, D3 positive including >=3 of 5 parts, D4 positive, overall and D3-4 positive unweighted and with odds, all versus V109. Inspect direct contacts separately and require stress checks before adopting.')

def transfer(d,starts,sizes,current,student,control):
    correction=SPEC['weight']*(standardize_by_query(d.group,student)-standardize_by_query(d.group,control))
    corrected=current+correction
    order=np.lexsort((d.item,-current,d.group))
    x=current[order]
    same=(d.group[order[1:]]==d.group[order[:-1]])&(x[1:]==x[:-1])
    tied=np.r_[False,same]|np.r_[same,False]
    out={k:current.copy() for k in NAMES[:2]}
    used={k:np.zeros(len(current),bool) for k in out}
    coverage=[]
    for r in range(10):
        ix=starts[sizes>r+1]+r
        ix=ix[~tied[ix]&~tied[ix+1]]
        i,j=order[ix],order[ix+1]
        assert np.array_equal(d.group[i],d.group[j])
        votes=np.sign(d.raw[j,:7]-d.raw[i,:7])
        valid=(votes!=0).all(1)
        count=(votes>0).sum(1)
        minority=np.minimum(count,7-count)
        reverse=corrected[j]>corrected[i]
        row=dict(position=r+1,untied=len(i),reversed=int(reverse.sum()))
        for name,m in [('split',3),('wider',2)]:
            eligible=(minority>=m)&valid
            keep=eligible&reverse&~used[name][i]&~used[name][j]
            a,b=i[keep],j[keep]
            out[name][a]=current[b]
            out[name][b]=current[a]
            used[name][a]=True
            used[name][b]=True
            row[name+'_eligible']=int(eligible.sum())
            row[name+'_moved']=len(a)
        coverage.append(row)
    for k,v in out.items():
        assert np.array_equal(v!=current,used[k]) and np.isfinite(v).all()
    return dict(**out,global_delta=corrected),coverage

def variants(b,a,base,v):
    z,w,w102=anchor(b,a,base,v)
    change=b.v12-swap(b,b.v12,[heads(b).mean(0)],1)
    old,new=(forecasts(b,folder).astype(float).prod(1) for folder in (V109,V120))
    cancel=np.add.reduceat(old*(-np.sign(change)),b.starts)<=0
    now=w102+np.repeat(cancel,b.sizes)*change
    out,coverage=transfer(b.d,b.starts,b.sizes,now,new,old)
    if b.d.name=='0':
        np.testing.assert_array_equal(new,old)
        for score in out.values():np.testing.assert_array_equal(score,now)
    write(OUT/f'coverage_{b.d.name}.json',coverage)
    with patch.object(contacts,'OUT',OUT):
        contacts.decompose(b,dict(v102=w102,v109=now,**out))
    with patch.object(contacts,'OUT',OUT/'solo'):
        contacts.decompose(b,dict(v102=old,v109=old,student=new))
    return dict(v67=z,v81=w,v102=w102,v109=now,tiny109=old,student=new,**out)

def analyse():
    df=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    assert len(df)==31292 and df.query_index.is_unique
    ref=pd.read_csv(V120/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[df.query_index]
    np.testing.assert_array_equal(df.tiny109,ref.teacher_control)
    np.testing.assert_array_equal(df.student,ref.student)
    groups=original().set_index('query_index').loc[df.query_index]
    np.testing.assert_array_equal(groups.day,df.day)
    df['component']=groups.component.to_numpy()
    parts=[]
    for i in range(5):
        parts.extend(json.loads((OUT/f'direct_{i}.json').read_text()))
        solo=json.loads((OUT/'solo'/f'direct_{i}.json').read_text())
        parts.extend(dict(r,ref='tiny109') for r in solo if r['model']=='student')
    direct=pd.DataFrame(parts)
    direct.to_csv(OUT/'direct_days.csv',index=False)
    tab=direct.drop(columns=['day','delta']).groupby(['model','ref']).sum()
    tab['delta']=(tab.contact_gain+tab.click_gain)/tab.n
    tab['direct_contacts']=tab.contact_gain/tab.n
    tab['direct_clicks']=tab.click_gain/tab.n
    tab.to_csv(OUT/'direct.csv')
    rows=[]
    for k in [*NAMES,'student']:
        prior='tiny109' if k=='student' else 'v109'
        np.testing.assert_allclose(tab.loc[(k,prior),'delta'],(df[k]-df[prior]).mean(),rtol=0,atol=1e-14)
        for label,q in [*df.groupby('day'),('all',df),('D1-4',df[df.day>0]),('D1-2',df[df.day.isin([1,2])]),('late',df[df.day>=3]),('contacts',df[df.n_contacts>0])]:
            cluster=pd.MultiIndex.from_frame(q[['day','component']])
            delta=q[k].to_numpy()-q[prior].to_numpy()
            c=ci(delta,np.ones(len(q)),cluster)
            rows.append(dict(model=k,period=label,ref=prior,n=len(q),ndcg=q[k].mean(),baseline=q[prior].mean(),delta=c['mean'],
                             low95=c['ci95'][0],high95=c['ci95'][1],weighted_delta=np.average(delta,weights=np.clip(q.pooled_odds,.2,5.)),
                             wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    pd.DataFrame(rows).to_csv(OUT/'matched.csv',index=False)
    print(tab.to_string())

if __name__=='__main__':
    run('v123/transfer.py',SPEC,variants,OUT,NAMES)
    contacts.against(OUT,NAMES)
    analyse()
