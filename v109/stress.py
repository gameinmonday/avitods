"""Thinning audit of V109. Recompute all 18 new inputs under each prior-search mask."""
from dataclasses import replace
from v102.stress import updates,stress79,ROOT,np,pd,write,json,patch,OUT as oldtrial
from v108 import signals
from v109.verify import OUT as trial,heads,swap,forecasts
from v107.model import SlateNet,predict,torch
from v6 import tiny
u=stress79.u
OUT=ROOT/'results_v109/stress'

class Feed:
    def __init__(self,raw,model,prior):
        self.data=raw
        self.model=model
        self.prior=prior
        self.reps=[]
    def setup(self,b,a):
        self.b=b
        self.a=a
        self.shape=u.array(b,'offer_shape','v2/cache')
        self.old=updates(b,a)[0]
        self.ref=swap(b,b.v12,[heads(b).mean(0)],1)
        self.pick=np.logical_or.reduceat(self.ref!=b.v12,b.starts)
        self.selected=np.flatnonzero(np.repeat(self.pick,b.sizes))
        self.rows=b.d.rows[self.selected]
        self.gain=np.zeros(len(b.d.rows))
        assert self.selected.size>0
        return self,self.old,[]
    def update(self,clock,mask):
        prev=self.prior(clock,mask)
        b=self.b
        ix=self.selected
        with patch.object(signals,'previous',return_value=prev):
            col,x=signals.block('train',np.arange(len(self.a)),b.d.group,self.a,self.shape)
        part=self.data
        r=self.rows
        mini=replace(part,x=np.column_stack((part.x[r],x[ix])),q=part.q[r],t=part.t[r],group=part.group[r],
                    cat=part.cat[r],day=part.day[r],y=None,names=part.names+col)
        pred=predict(self.model,mini,np.arange(len(ix)))
        self.gain[ix]=np.prod(pred.astype(float),axis=1)
        diff=b.v12-self.ref
        override=np.add.reduceat(self.gain*(-np.sign(diff)),b.starts)<=0
        if not self.reps:
            assert np.all(mask)
            np.testing.assert_array_equal(x,np.load(signals.OUT/'inputs_train.npy',mmap_mode='r')[b.d.rows])
            p=forecasts(b,trial)
            np.testing.assert_allclose(p[ix],pred,rtol=0,atol=7e-7)
            full=np.add.reduceat(np.prod(p.astype(float),axis=1)*(-np.sign(diff)),b.starts)<=0
            np.testing.assert_array_equal(override,full)
        self.delta=np.repeat(override,b.sizes)*diff
        self.reps.append(dict(kept=int(mask.sum()),swaps=int(self.pick.sum()),cancelled=int((override&self.pick).sum())))
        return prev
    def __getitem__(self,k):return self.old[k]+self.delta

def main():
    torch.set_num_threads(1)
    raw=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    model=SlateNet(len(raw.names)+18)
    model.load_state_dict(torch.load(trial/'late.pt',map_location='cpu',weights_only=True))
    source=stress79.original()
    data=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip')
    source=source.merge(data[['query_index','day','v102','veto']],on=['day','query_index'],validate='1:1')
    source['recent_budget']=source.veto
    source['retained_reference']=source.v102
    shares=np.array(json.loads((stress79.previous_stress.OUT/'report.json').read_text())['fractions'])
    prev=pd.read_csv(stress79.previous_stress.OUT/'summary.csv',float_precision='round_trip')
    old=pd.read_csv(oldtrial/'summary.csv',float_precision='round_trip')
    samples={};audit={}
    for day in [3,4]:
        feed=Feed(raw,model,u.prior_rows)
        with patch.object(stress79,'price_changes',side_effect=feed.setup),patch.object(u,'prior_rows',side_effect=feed.update):
            frames,*_=stress79.matched(day,source,shares,prev)
        assert len(feed.reps)==13
        audit[str(day)]=feed.reps
        for k,x in frames.items():
            x['veto']=x.recent_budget;x['v102']=x.retained_reference
            before=old[(old.scenario==k)&(old.period==f'day{day}')&(old.model=='different')&(old.ref=='v81')].iloc[0]
            np.testing.assert_allclose(x.v102.mean(),before.ndcg,rtol=0,atol=2e-15)
            samples.setdefault(k,[]).append(x)
        del feed
    rows=[]
    samples['full']=[source[source.day==i] for i in [3,4]]
    for k,frames in samples.items():
        f=pd.concat(frames,ignore_index=True)
        for period,x in [('day3',frames[0]),('day4',frames[1]),('late',f),('contacts',f[f.n_contacts>0])]:
            rows.extend(stress79.compare(x,k,period,['veto'],['v102','v67','blend99']))
    out=pd.DataFrame(rows)
    OUT.mkdir(parents=True,exist_ok=True)
    out.to_csv(OUT/'summary.csv',index=False)
    write(OUT/'recipe.json',dict(masks=u.SPEC['seeds'],shares=shares.tolist(),cutoffs=stress79.s40.CUTS,
            coverage=audit,checks='Recompute V109 earlier slate features and inference on complete affected slates after each exposure mask. View censoring applies to the downstream V102 terms as before. Supplied history counts in the neural network inputs held constant, as in V6. All 12 V102 reference means identical.'))
    print(out[(out.scenario.isin(['test_mix','full']))&(out.period=='late')].to_string(index=False))
if __name__=='__main__':main()
