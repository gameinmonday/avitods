"""Compare V209 with a control using literal shape codes. Never export scores."""
import json
from v212.literal import OUT as ROOTOUT,CACHE,sha,ROOT
from v209.verify import budget,permutations,movement,arr,DEST
from v203.check import anchor,trial,verify,paired,cold,pd,np,write
from v186.context import original,ci
OUT=ROOTOUT/'control'
NAMES=['v201','v209','literal']
SPEC=dict(primary='literal',anchor='V209 joint',
    sources={p:sha(ROOT/p) for p in ['v212/literal.py','v209/verify.py','v209/combine.py','results_v212/refit.json']},
    rule='Repeat V209 with all rules unchanged and the six regressions refit using literal token shape equality. No additional tuning.',
    check='Positive and comparable deltas against V201. Confirm historical V209 scores. Report order sensitivity on test without writing a submission.')

class Control:
    def __init__(self):
        cfg=json.loads((ROOTOUT/'refit.json').read_text())
        assert sha(CACHE)==cfg['offsets_sha256']
        with np.load(CACHE) as data:self.all={k:data[k] for k in data.files}
        self.movement={}
    def execute(self,g,a,s,split,tag,ix):
        p=budget(g,a)
        old=self.all['old_'+split][ix]
        new=self.all[split][ix]
        starts,before,first0,last0,_,s0=permutations(g,s,old,p)
        starts,before,first1,last1,_,s1=permutations(g,s,new,p)
        self.movement[str(tag)]=dict(rows=len(s),queries=len(starts),different_offsets=int((old!=new).sum()),
            offsets_on_queries=int(np.logical_or.reduceat(old!=new,starts).sum()),first=movement(first0,first1,starts),
            full=movement(last0,last1,starts),vs_v201=movement(before,last1,starts))
        return dict(v201=s,v209=s0,literal=s1)
    def __call__(self,b,a,z):
        pred=self.execute(b.d.group,a,anchor(b,a,z),'train',b.d.name,b.d.rows)
        verify(b,pred['v209'],ROOT/'results_v209/combined','joint')
        return pred
    def gap(self,b,a,s):
        return self.execute(b.d.group,a,s,'gap','gap',slice(None))
    def test(self):
        g=arr('g','test');a=arr('X','test')
        s=np.load(ROOT/'results_v201/decision/follow/scores.npy')
        pred=self.execute(g,a,s,'test','test',slice(None))
        np.testing.assert_array_equal(pred['v209'],np.load(DEST/'scores.npy'))
        write(OUT/'movement.json',self.movement)

def report():
    table=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    table['component']=original().set_index('query_index').loc[table.index,'component']
    rows=[]
    for d,f in [*table.groupby('day'),('all',table),('early',table[table.day<3]),('late',table[table.day>=3]),('contact',table[table.n_contacts>0]),
                *[(f'd3_{k}',x) for k,x in table[table.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k,r in [('literal','v201'),('v209','v201'),('literal','v209')]:
            diff=(f[k]-f[r]).to_numpy()
            if np.all(diff==0):bound=[0.,0.]
            else:bound=ci(diff,np.ones(len(f)),groups)['ci95']
            rows.append(dict(period=str(d),model=k,reference=r,n=len(f),ndcg=f[k].mean(),reference_ndcg=f[r].mean(),delta=diff.mean(),low95=bound[0],high95=bound[1],
                        weighted=np.average(diff,weights=f.pooled_odds.clip(.2,5.)),wins=int(np.sum(diff>1.e-14)),losses=int(np.sum(diff< -1.e-14))))
    df=pd.DataFrame(rows)
    df.to_csv(ROOTOUT/'comparisons.csv',index=False)
    print(df[df.period.isin(['all','late'])].to_string(index=False),flush=True)
    gap=pd.read_csv(OUT/'gap.csv')
    ref=pd.read_csv(ROOT/'results_v209/combined/gap.csv').set_index('model')
    assert abs(gap.loc[gap.model=='v209','ndcg'].item()-ref.loc['joint','ndcg'])<1.e-14
    path=ROOTOUT/'gap/vs_v201.csv';path.parent.mkdir(exist_ok=True,parents=True)
    gap.to_csv(path,index=False)
    act=pd.read_csv(OUT/'actions_vs_v201.csv')
    for key in ['v209','literal']:
        a=act[act.name==key]
        for tag,sub in [('all',a),('late',a[a.day>=3])]:
            print('contacts',key,tag,sub.weighted_contacts.sum()/sub.n.sum())
if __name__=='__main__':
    c=Control()
    trial('v212/control.py',SPEC,OUT,c,NAMES)
    paired(OUT,NAMES)
    cold(OUT,c.gap)
    c.test()
    report()
