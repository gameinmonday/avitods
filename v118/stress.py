"""Replay the V109 stress, rebuilding A-B-C links for each history mask and view horizon."""
import resource
from v109.stress import Feed,ROOT,stress79,u,tiny,SlateNet,torch,write,pd,json,np,patch
from v109.stress import OUT as V109,trial as model_dir
from v118.trajectory import keys,history,OUT as trial
from v118.chain import corrections
from v118.skip import adjustment
from v19.bench import digest
OUT=ROOT/'results_v118/stress'

class Reference:
    def __init__(self,feed):self.feed=feed
    def __getitem__(self,j):return self.feed.old[j]+self.feed.delta

class ChainFeed(Feed):
    def setup(self,b,a):
        super().setup(b,a)
        self.items=keys('train')[b.d.rows]
        return self,Reference(self),[]
    def update(self,clock,mask):
        self.pointers=super().update(clock,mask)
        self.reps[-1]['active']={}
        return self.pointers
    def __getitem__(self,k):
        x=self.a.copy()
        cut=stress79.s40.CUTS[k]
        hide=(x[:,8]>0)&(x[:,10]<cut)
        x[hide,8]=0
        d=adjustment(self.b,x,prior=self.pointers,item=self.items)
        self.reps[-1]['active'][str(cut)]=dict(rows=int(np.count_nonzero(d)),queries=int(np.logical_or.reduceat(d!=0,self.b.starts).sum()))
        if len(self.reps)==1:
            direct=corrections(x,history(self.b,x))['intermittent']
            np.testing.assert_array_equal(direct,d)
        return super().__getitem__(k)+d

def main():
    torch.set_num_threads(1)
    raw=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    model=SlateNet(len(raw.names)+18)
    model.load_state_dict(torch.load(model_dir/'late.pt',map_location='cpu',weights_only=True))
    source=stress79.original()
    data=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip')
    source=source.merge(data[['query_index','day','v109','intermittent']],on=['day','query_index'],validate='1:1')
    assert len(source)==31292
    source['recent_budget']=source.intermittent
    source['retained_reference']=source.v109
    shares=np.array(json.loads((stress79.previous_stress.OUT/'report.json').read_text())['fractions'])
    prev=pd.read_csv(stress79.previous_stress.OUT/'summary.csv',float_precision='round_trip')
    old=pd.read_csv(V109/'summary.csv',float_precision='round_trip')
    locked=json.loads((V109/'recipe.json').read_text())
    samples={};audit={}
    for day in [3,4]:
        feed=ChainFeed(raw,model,u.prior_rows)
        with patch.object(stress79,'price_changes',side_effect=feed.setup),patch.object(u,'prior_rows',side_effect=feed.update):
            frames,*_=stress79.matched(day,source,shares,prev)
        assert len(feed.reps)==13
        for row,ref in zip(feed.reps,locked['coverage'][str(day)]):
            assert {k:row[k] for k in ref}==ref
        audit[str(day)]=feed.reps
        for k,x in frames.items():
            x['intermittent']=x.recent_budget;x['v109']=x.retained_reference
            before=old[(old.scenario==k)&(old.period==f'day{day}')&(old.model=='veto')&(old.ref=='v102')].iloc[0]
            np.testing.assert_allclose(x.v109.mean(),before.ndcg,rtol=0,atol=2e-15)
            samples.setdefault(k,[]).append(x)
        print('verified',day,len(frames),'reference means',flush=True)
        del feed
    rows=[]
    samples['full']=[source[source.day==i] for i in [3,4]]
    for k,frames in samples.items():
        f=pd.concat(frames,ignore_index=True)
        for period,x in [('day3',frames[0]),('day4',frames[1]),('late',f),('contacts',f[f.n_contacts>0])]:
            rows.extend(stress79.compare(x,k,period,['intermittent'],['v109','v67','blend99']))
    out=pd.DataFrame(rows)
    OUT.mkdir(parents=True,exist_ok=True)
    out.to_csv(OUT/'summary.csv',index=False)
    write(OUT/'recipe.json',dict(masks=u.SPEC['seeds'],shares=shares.tolist(),cutoffs=stress79.s40.CUTS,
            coverage=audit,source_sha256={s:digest(ROOT/'v118'/s) for s in ['trajectory.py','chain.py','skip.py','stress.py']},
            checks='For every mask recompute V109 and same-day repeat pointers. For each horizon rebuild both prior links and the skip correction with changed pre-show item views. Verify all 12 masked reference means and every mask and veto count against V109 stress. The full-history intermittent arrays agree elementwise with the original trial on D3 and D4.',
            peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print(out[(out.scenario.isin(['test_mix','full']))&(out.ref=='v109')].to_string(index=False))
if __name__=='__main__':main()
