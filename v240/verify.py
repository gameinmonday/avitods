"""Small deterministic tests for chronology, identity exclusion and peer ranks."""
import json
import numpy as np
from v240.build import ROOT, ROW, generate, compile_engine, sha, folds
from v240.rules import changes
from v190.tokens import encode

def make(rows):
    x=np.zeros(len(rows),dtype=ROW)
    for i,(ident,day,price,center,age,cat,q,words) in enumerate(rows):
        r=x[i]
        r['id'],r['day'],r['price'],r['relative'],r['click']=ident,day,price,center,center-5
        r['age'],r['category'],r['query'],r['location']=age,cat,q,17
        r['length']=len(words)
        r['words'][:len(words)]=np.sort(words)
    return x

def token_checks(engine):
    inputs=['Стул для кухни на кухне стул', 'Стул кухни кухне', '', 'Повтор повтор повтор',
            ' '.join(map(str,range(40)))]
    tokens=np.zeros((len(inputs),14,3),np.int32)
    for j,title in enumerate(inputs):
        x=encode(title,14)
        tokens[j,:len(x)]=x
    rows=np.zeros(len(inputs),dtype=ROW)
    engine.encode(rows.ctypes.data,tokens.ctypes.data,len(rows))
    np.testing.assert_array_equal(rows['length'],[3,3,0,1,12])
    np.testing.assert_array_equal(rows['words'][0],rows['words'][1])
    for n,w in zip(rows['length'],rows['words']):
        assert (np.diff(w[:n].astype(np.int64))>0).all() and (w[n:]==0).all()
    return len(inputs)

def snapshot_checks(engine):
    same=(3,7,9)
    # Listing 3 contributes one snapshot at price 30, center=(2+4)/2=3.
    a=[(i,0,10*i,i,1,11,0,same) for i in [1,2,4,5]]+[
        (3,1,30,2,5,11,0,same),(3,1,30,4,6,11,0,same),
        (3,1,90,-5,4,11,0,same),(3,0,35,10,7,11,0,same),
        (8,0,10,1,1,11,0,same),      # the current listing
        (9,0,10,1,1,13,0,same),      # different category
        (10,0,10,1,1,11,0,(3,6,8)), # one shared term
        (11,0,10,1,1,11,0,()),       # no title
        (12,0,0,1,1,11,0,same),      # zero price
        (13,0,10,1,1,11,0,(29,)),    # exact single word
        (14,2,20,1,1,11,0,same),     # prediction date
        (15,4,20,1,1,11,0,same),     # future
    ]
    targets=[(8,2,p,c,2,11,0,same) for p,c in [(30,3),(10,4.5),(70,10),(10,2),(0,1)]]
    targets.extend([(8,2,15,2,2,11,0,(29,)),(8,2,5,1,2,11,0,(3,))])
    x=make(a)
    out,count=generate(engine,x,make(targets),'2')
    assert count==[9]
    np.testing.assert_array_equal(out[:,0],[5,5,5,5,0,1,0])
    np.testing.assert_array_equal(out[:4,10],np.float16([.5,.1,1.,.1]))
    np.testing.assert_array_equal(out[:4,16],np.float16([.5,.8,1.,.3]))
    np.testing.assert_array_equal(out[:4,8],np.float16(np.log(30.)))
    assert out[0,14]==3 and out[0,15]==1 and out[0,7]==np.float16(.2)
    raw=np.zeros((len(targets),9))
    raw[:,1]=make(targets)['price']
    d=changes(raw,out)['demand']
    np.testing.assert_array_equal(d,[0,.1,-.1,0,0,0,0])
    raw[1:3,8]=1
    assert (changes(raw,out)['demand']==0).all()
    before=generate(engine,x[x['day']<2],make(targets),'2')[0]
    np.testing.assert_array_equal(out,before)
    return len(targets)

def fold_checks(engine):
    x=make([(i,0,i,1,2,7,q,(1,3)) for i,q in enumerate([0,1,0,1,0,1,1],1)])
    f=folds(x)
    assert set(f)=={0,1}
    out,counts=generate(engine,x,x,'0')
    assert counts==[4,3] and (out[:,5]==0).all()
    for i,t in enumerate(x):
        prices=x['price'][f!=f[i]]
        assert out[i,0]==len(prices) and out[i,10]==np.float16((prices<t['price']).mean())
    return len(x)

def cap_checks(engine):
    rng=np.random.default_rng(20261212)
    # Complete postings, identical titles, equal cosine. Ties use ascending listing IDs.
    x=make([(i,0,i,i,1,33,1,(7,8)) for i in rng.permutation(np.arange(1,42))])
    candidates=make([(i,1,i,42-i,1,33,1,(7,8)) for i in range(1,42)])
    out,_=generate(engine,x,candidates,'1')
    for target,r in zip(candidates,out):
        peers=np.sort(x['price'][x['id']!=target['id']])[:24]
        assert r[0]==24 and r[1]==40
        assert r[10]==np.float16((peers<target['price']).mean())
        expected=(peers<target['relative']).mean()+.5*(peers==target['relative']).mean()
        assert r[16]==np.float16(expected)
    return len(candidates)

if __name__=='__main__':
    engine=compile_engine()
    counts={f.__name__:f(engine) for f in (token_checks,snapshot_checks,fold_checks,cap_checks)}
    keys=['v240/verify.py','v240/peers.cpp','v240/build.py','v240/rules.py','v190/tokens.py']
    rec=dict(counts=counts,source={k:sha(ROOT/k) for k in keys})
    (ROOT/'results_v240/verify.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(counts)
