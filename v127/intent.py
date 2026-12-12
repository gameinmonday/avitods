"""Test V125 only where V112 gives pre-ranking evidence of high contact propensity."""
import json,lightgbm as lgb
from v114.ablate import decompose,ROOT,run,np,against,pd,write
from v112.verify import read,actions
from v125.boost import features,OUT as MODEL,SPEC as SETTINGS
OUT=ROOT/'results_v127/intent'
NAMES=['relative','absolute','leaders']
SPEC=dict(primary='relative',anchor='V109 veto',source='V125 context',network='V112 expected and normalized heads',
    rule='Run V125 on complete slates only above upper quartile of OOF query contact tendency from allowed historical dates. Primary: sum of P(contact) / sum of P(action). Controls: absolute sum of P(contact), or share in V109 top 10. No modification on dates 0 and 1.',
    motivation='The V125 context variant helped the direct contact contribution on all three active dates, hurt clicks on D3. Use forecasts, never actual contacts, to identify slates for the adjustment.',
    gate='Positive D2, D3 with >=3 positive parts, D4, all, late and weighted late and all, positive direct contact effect and contact-stratum gain versus V109. Then stress/gap. Validation dates have been reused.')
def shift(b,a,parts,z):
    if int(b.d.name)<=1:return np.zeros_like(z)
    x,cols,stops=features(b,a,parts,z)
    model=lgb.Booster(model_file=str(MODEL/f'day{b.d.name}_context.txt'))
    assert model.feature_name()==cols[:stops['context']]
    raw=model.predict(x[:,:stops['context']],num_threads=1,raw_score=True)
    delta=raw-np.repeat(np.add.reduceat(raw,b.starts)/b.sizes,b.sizes)
    return np.clip((SETTINGS['shrink']/SETTINGS['offset'])*delta,-SETTINGS['clip'],SETTINGS['clip'])
def intent(b,z):
    f=read(b)
    contact=(f['expected']-f['act'])/2.
    assert np.all((contact>=0)&(contact<=f['act']))
    total=lambda x:np.add.reduceat(x,b.starts)
    top=np.lexsort((b.d.item,-z,b.d.group))
    leader=np.zeros(len(z),bool)
    leader[top]=(np.arange(len(z))-np.repeat(b.starts,b.sizes))<10
    return dict(relative=total(contact)/total(f['act']),absolute=total(contact),leaders=total(contact*leader)/total(f['act']*leader))
class Trial:
    def __init__(self):self.log=[];self.hist=[]
    def __call__(self,b,a,base,v):
        anchors,parts=decompose(b,a,base,v)
        z=anchors['v109'];boost=shift(b,a,parts,z)
        tendency=intent(b,z)
        prior=SETTINGS['schedule'][b.d.name]
        scores={};stats={}
        for k,x in tendency.items():
            q=float(np.quantile(np.concatenate([self.hist[d][k] for d in prior]),.75)) if prior else None
            gate=x>q if prior else np.zeros(len(x),bool)
            stats[k]=dict(dates=prior,threshold=q,active=int(gate.sum()),queries=len(x))
            scores[k]=z+np.repeat(gate,b.sizes)*boost
        self.hist.append(tendency)
        self.log.extend(actions(b,dict(v109=z,**scores)))
        write(OUT/f'day{b.d.name}.json',stats)
        return anchors|dict(context=z+boost)|scores
if __name__=='__main__':
    fn=Trial()
    run('v127/intent.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    f=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    old=pd.read_csv(MODEL/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(old.loc[f.query_index,'context'],f.context)
    tab=pd.DataFrame(fn.log)
    tab.to_csv(OUT/'actions.csv',index=False)
    print(tab.drop(columns='day').groupby('name').sum())
