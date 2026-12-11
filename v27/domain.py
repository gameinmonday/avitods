"""V11 cross-fit domain odds for both sides of the train/test split. Labels never enter the classifier."""
from v11.shift_audit import query_table,PARAM,FEATURES,ID
from sklearn.model_selection import StratifiedKFold
import pandas as pd
import numpy as np
import lightgbm as lgb
from v19.bench import ROOT,write,digest
OUT=ROOT/'results_v27/domain'
def fit():
    OUT.mkdir(exist_ok=True,parents=True)
    train=query_table('train')
    test=query_table('test')
    X=pd.concat([train[FEATURES],test[FEATURES]],ignore_index=True)
    domain=np.r_[np.zeros(len(train),np.uint8),np.ones(len(test),np.uint8)]
    p=np.full(len(X),np.nan)
    folds=np.full(len(X),-1,dtype='int8')
    for f,(ix,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=4729).split(domain,domain)):
        ds=lgb.Dataset(X.iloc[ix],label=domain[ix],weight=len(ix)/(2*np.bincount(domain[ix])[domain[ix]]),categorical_feature=['category'])
        model=lgb.train(PARAM,ds,num_boost_round=85)
        p[val]=model.predict(X.iloc[val],num_threads=1);folds[val]=f
        model.save_model(str(OUT/f'classifier_{f}.txt'))
    odds=p/(1-p)
    assert np.isfinite(odds).all()
    ref=ROOT/'results_v11/shift/oof_query_odds.csv.gz'
    if ref.is_file():
        prev=pd.read_csv(ref,dtype={ID:str}) 
        np.testing.assert_array_equal(prev[ID],train[ID])
        np.testing.assert_array_equal(prev.pooled_fold,folds[:len(train)])
        np.testing.assert_allclose(prev.pooled_odds,odds[:len(train)],rtol=1e-10,atol=1e-12)
    for name,n,start in [('train',len(train),0),('test',len(test),len(train))]:
        np.save(OUT/f'{name}.npy',odds[start:start+n])
    shares={str(d):float(np.mean(odds[len(train):][test.day.to_numpy()==d]<1)) for d in np.unique(test.day)}
    write(OUT/'report.json',{'seed':4729,'train':len(train),'test':len(test),'odds_below_1_by_test_day':shares,
        'odds_below_1_test':int((odds[len(train):]<1).sum()),'test_sha256':digest(OUT/'test.npy'),
        'same_as_v11':bool(ref.is_file()),'classifier_sha256':[digest(OUT/f'classifier_{f}.txt') for f in range(5)]})
    print(shares,flush=True)
if __name__=='__main__':fit()
