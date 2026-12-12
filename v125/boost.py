"""LightGBM on whole OOF slates with an explicit V109 offset in the softmax."""
import json
from dataclasses import dataclass
from unittest.mock import patch
import lightgbm as lgb
from evaluate import PreparedNDCG
from v114.ablate import ROOT,write,np,pd,run,against,decompose
from v111 import contacts

OUT=ROOT/'results_v125/boost'
NAMES=['context','layers','calibrated']
BASE=['user_views_7d','user_item_views_7d','user_logcat_views_7d','user_item_hours_since_view',
      'user_logcat_view_share_7d','user_logcat_hours_since_view','price_vs_user_logcat_median_7d',
      'user_item_views_7d_any_fraction','pctr','pctr_pct','price','price_pct','price_share',
      'item_age_days','item_age_days_pct','location_id_share']
PARAMS=dict(num_threads=1,deterministic=True,force_col_wise=True,seed=12501,learning_rate=.07,
            num_leaves=4,max_depth=2,min_data_in_leaf=1000,min_sum_hessian_in_leaf=20.,
            lambda_l2=120.,lambda_l1=2.,min_gain_to_split=.5,max_bin=31,verbosity=-1,
            boost_from_average=False,metric='None')
SPEC=dict(primary='context',anchor='V109 veto',schedule={'0':[],'1':[],'2':[0],'3':[0,1],'4':[0,1,2]},
          rounds=18,params=PARAMS,lightgbm=lgb.__version__,offset=.6,shrink=.30,clip=.12,
          objective='Negative sum of (target/IDCG) times log softmax(.6*V109+tree_sum), grouped by whole eligible query. Exact gradient and diagonal Hessian. Retain zero-target rows. Skip zero-IDCG slates.',
          features='V114 terms, activations, aggregate intensity and disagreement, query size plus eight expert dispersion and history/price/pctr/age. Layers control omits expert dispersion and base data. Calibrated control adds raw V109 score and rank.',
          base=BASE,rule='Center the tree output on each full slate, then add clip(.30/.60 * centered, -.12, .12) to V109. One fixed model per scheduled training set and feature block. No validation checkpoint selection.',
          gate='D0 and D1 frozen. Require D2, D3 with 3+ parts, D4, late and pooled positive vs V109. Require positive shifted late and pooled. Inspect direct contacts. Require stress and gap separately before adoption.')

class Objective:
    def __init__(self,score,gain,sizes):
        self.offset=SPEC['offset']*score.astype(float)
        self.gain=gain.astype(float)
        self.sizes=sizes
        self.starts=np.cumsum(sizes)-sizes
        assert len(self.offset)==len(gain)==sizes.sum() and sizes.min()>=1
        self.mass=np.repeat(np.add.reduceat(self.gain,self.starts),sizes)
        self.calls=0
    def probability(self,f):
        z=self.offset+f
        e=np.exp(z-np.repeat(np.maximum.reduceat(z,self.starts),self.sizes))
        return e/np.repeat(np.add.reduceat(e,self.starts),self.sizes)
    def derivatives(self,f):
        p=self.probability(f)
        return self.mass*p-self.gain,self.mass*p*(1.-p)
    def __call__(self,f,data):
        if self.calls==0:
            assert not np.any(f)
            np.testing.assert_array_equal(data.get_group(),self.sizes)
        self.calls+=1
        gradient,hessian=self.derivatives(f)
        assert np.abs(np.add.reduceat(gradient,self.starts)).max()<1e-12
        assert np.isfinite(hessian).all() and (hessian>=0).all()
        return gradient,hessian

def check_derivatives():
    lengths=np.array([4,3,2,1])
    y=np.array([1,0,3,0,0,1,0,0,0,1])
    m=PreparedNDCG(np.repeat(np.arange(4),lengths),np.arange(len(y)),y)
    g=y/np.repeat(np.where(m.ideal>0,m.ideal,1.),lengths)
    score=np.array([.4,-1.,1.,2.,0.,-.2,.1,3.,-1.,.01])
    f=np.linspace(-.2,.3,len(y))
    loss=Objective(score,g,lengths)
    grad,hess=loss.derivatives(f)
    np.testing.assert_allclose(np.add.reduceat(grad,loss.starts),0.,rtol=0,atol=1e-14)
    np.testing.assert_array_equal(grad[-3:],np.zeros(3))
    np.testing.assert_array_equal(hess[-3:],np.zeros(3))
    def value(a):
        s=.6*score+a
        return -sum(w@(x-np.log(np.exp(x).sum())) for x,w in zip(np.split(s,loss.starts[1:]),np.split(g,loss.starts[1:])))
    eps=1.e-4
    dirs=eps*np.eye(len(y))
    above=np.array([value(f+d) for d in dirs])
    below=np.array([value(f-d) for d in dirs])
    error1=float(np.max(np.abs((above-below)/(2*eps)-grad)))
    error2=float(np.max(np.abs((above+below-2*value(f))/(eps*eps)-hess)))
    assert error1<1.e-8 and error2<1.e-6
    np.testing.assert_allclose(loss.probability(f+np.repeat([10000.,-10000.,35.,-.1],lengths)),
                               loss.probability(f),rtol=0,atol=1.e-12)
    write(OUT/'gradient.json',dict(gradient_error=error1,diagonal_hessian_error=error2,
                                 queries=len(lengths),zero_gain=True,singleton=True,shift_invariant=True))

def features(b,a,parts,score):
    columns={}
    total=np.zeros_like(score)
    sq=np.zeros_like(score)
    absolute=np.zeros_like(score)
    pos=np.zeros(len(score),np.int16)
    neg=np.zeros(len(score),np.int16)
    for key,x in parts.items():
        # Ignore cancellation noise from subtracting two large upstream scores.
        live=np.abs(x)>1e-12
        columns['term_'+key]=np.where(live,x,0.).astype(np.float32)
        columns['active_'+key]=live
        total+=x
        sq+=x*x
        absolute+=np.abs(x)
        pos+=x>1e-12
        neg+=x< -1e-12
    columns.update(total=total,absolute=absolute,energy=sq,opposition=absolute-np.abs(total),
                   active_count=pos+neg,positive=pos,negative=neg,query_size=np.repeat(b.sizes,b.sizes))
    stops={'layers':len(columns)}
    columns.update(expert_sd=b.d.z.std(1),expert_span=np.ptp(b.d.z,axis=1))
    src=json.loads((ROOT/'cache/names.json').read_text())
    for k in BASE:columns[k]=a[:,src.index(k)]
    stops['context']=len(columns)
    order=np.lexsort((b.d.item,-score,b.d.group))
    rank=np.empty(len(score),np.int32)
    rank[order]=1+np.arange(len(score))-np.repeat(b.starts,b.sizes)
    columns.update(v109_score=score,v109_rank=rank)
    stops['calibrated']=len(columns)
    x=np.empty((len(score),len(columns)),dtype=np.float32,order='F')
    for j,col in enumerate(columns.values()):x[:,j]=col
    assert not np.isinf(x).any()
    return x,list(columns),stops

@dataclass
class History:
    x:np.ndarray
    score:np.ndarray
    gain:np.ndarray
    sizes:np.ndarray
    ids:np.ndarray

def capture(b,x,score):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    valid=m.ideal>0
    eligible=np.repeat(valid,m.sizes)
    n=m.sizes[valid]
    gain=b.d.y[eligible].astype(float)/np.repeat(m.ideal[valid],n)
    assert np.all((gain>=0)&(gain<=1)) and np.all((gain>0)==(b.d.y[eligible]>0))
    return History(x[eligible],score[eligible],gain,n,m.group_ids[valid])

def fit(day,name,history,names,x,b):
    columns=len(names)
    train=np.concatenate([t.x[:,:columns] for t in history])
    score,gain,sizes,ids=[np.concatenate([getattr(t,k) for t in history]) for k in ('score','gain','sizes','ids')]
    assert len(np.unique(ids))==len(ids) and not np.isin(ids,b.d.group[b.starts]).any()
    loss=Objective(score,gain,sizes)
    data=lgb.Dataset(train,group=sizes,label=gain,feature_name=names)
    # LightGBM deep-copies the parameter dictionary. Keep the call counter in a closure.
    def objective(pred,dataset):return loss(pred,dataset)
    model=lgb.train(dict(**PARAMS,objective=objective),data,num_boost_round=SPEC['rounds'])
    assert loss.calls==SPEC['rounds'],loss.calls
    path=OUT/f'day{day}_{name}.txt'
    model.save_model(str(path))
    del data,train
    raw=model.predict(x[:,:columns],num_threads=1,raw_score=True)
    np.testing.assert_allclose(raw[:1000],lgb.Booster(model_file=str(path)).predict(
         x[:1000,:columns],num_threads=1,raw_score=True),rtol=0,atol=1e-14)
    delta=raw-np.repeat(np.add.reduceat(raw,b.starts)/b.sizes,b.sizes)
    scale=SPEC['shrink']/SPEC['offset']
    limit=SPEC['clip']
    shift=np.clip(scale*delta,-limit,limit)
    assert np.isfinite(shift).all() and np.abs(shift).max()<=limit
    stats=dict(features=names,queries=len(sizes),rows=len(gain),trees=model.num_trees(),
               feature_gain=dict(zip(names,model.feature_importance('gain').tolist())),
               max_change=float(np.abs(shift).max()),mean_abs_change=float(np.abs(shift).mean()),
               clipped=int((np.abs(shift)>=limit).sum()))
    print(day,name,len(sizes),stats['trees'],stats['max_change'],flush=True)
    return shift,stats

class Trial:
    def __init__(self):self.history={}
    def __call__(self,b,a,base,v):
        day=int(b.d.name)
        anchors,parts=decompose(b,a,base,v)
        score=anchors['v109']
        x,columns,stops=features(b,a,parts,score)
        if day==0:self.schema=columns
        assert columns==self.schema
        dates=SPEC['schedule'][str(day)]
        assert dates==list(range(day-1)) and all(d<=day-2 for d in dates)
        out={};audit={}
        for name in NAMES:
            if dates:
                shift,audit[name]=fit(day,name,[self.history[k] for k in dates],columns[:stops[name]],x,b)
                out[name]=score+shift
            else:out[name]=score
        write(OUT/f'day{day}.json',dict(history=dates,fits=audit))
        if day<3:self.history[day]=capture(b,x,score)
        del x
        with patch.object(contacts,'OUT',OUT):
            contacts.decompose(b,dict(v102=anchors['v102'],v109=score,**out))
        return anchors|out

if __name__=='__main__':
    check_derivatives()
    run('v125/boost.py',SPEC,Trial(),OUT,NAMES)
    against(OUT,NAMES)
    from v125.report import analyse
    analyse()
