"""Apply a conditional normalized-gain veto only to the V67 exchange. Rebuild V102 first."""
from dataclasses import replace
import hashlib,io,json
from v102.export import ROOT,score as v102,filehash,write,np,pd,KEYS,TYPES,PackingReference,diff
from v67.export import tiny,checkpoint,SEEDS,probabilities,swap,torch
from v108.predict import inputs,infer
from v19.bench import digest
OUT=ROOT/'results_v109/decision'
V102_SHA='8e51bd37399748bcc90a5985de3c83bc11258a8ca8de06a7f11d9f34d1bdbb6c'
V102_TXT='ccff81260aa0dc050ff55574e5f32982888ce022fab8d58001160cdd006225db'
def choice():
    family=ROOT/'v109/reference/combined'
    if not (family/'test.pt').exists():family=ROOT/'results_v109/combined'
    paths=['v109/verify.py','v109/train.py','v107/model.py','v108/signals.py','v108/predict.py']
    return dict(selected='veto',sha256=digest(ROOT/'v109/decision.py'),source_sha256={x:digest(ROOT/x) for x in paths},
                weights=digest(family/'test.pt'),prior=V102_SHA,rule='Cancel the V67 exchange when the challenger expected normalized gain from V109 is no larger than the incumbent. All later adjustments unchanged.')
def score(b,base):
    torch.set_num_threads(1)
    prior=v102(b,base)['different']
    buf=io.BytesIO();np.save(buf,prior,allow_pickle=False)
    assert hashlib.sha256(buf.getbuffer()).hexdigest()==V102_SHA
    path=ROOT/'data/test.csv.gz'
    keys,data=inputs(path)
    np.testing.assert_array_equal(data.group,b.d.group)
    ph=infer(data,109,False)
    saved=ROOT/'results_v109/combined/test.npy'
    if saved.is_file():np.testing.assert_array_equal(ph,np.load(saved))
    gain=ph.astype(float).prod(1)
    old=replace(data,names=data.names[:-18],x=data.x[:,:-18])
    p=[probabilities(b.d)]
    for s in SEEDS:
        net,spec=tiny.load_checkpoint(checkpoint(s))
        probs=tiny.predict_proba(net,spec,old)
        from v67.vote import OUT as oldfolder
        previous=oldfolder/f'seed{s}/test.npy'
        if previous.exists():np.testing.assert_array_equal(probs,np.load(previous))
        p.append(probs)
    used=swap(b,b.v12,[np.mean(p,axis=0)],1)
    eligible=np.logical_or.reduceat(used!=b.v12,b.starts)
    cancel=eligible&(np.add.reduceat(gain*np.sign(used-b.v12),b.starts)<=0)
    pred=prior+np.repeat(cancel,b.sizes)*(b.v12-used)
    assert np.isfinite(pred).all()
    assert np.all(np.add.reduceat((pred!=prior).astype(int),b.starts)==2*cancel)
    ref=PackingReference(pd.read_csv(path,usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    np.testing.assert_array_equal(ref.positions,b.d.item)
    np.testing.assert_array_equal(ref.groups,b.d.group)
    assert not keys.duplicated().any()
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')[b.starts]
    write(OUT/'vs_v102.json',dict(prior_packed_sha256=V102_TXT,prior_scores_sha256=V102_SHA,
        swaps=int(eligible.sum()),affected_searches=int(cancel.sum()),changed_scores=int((pred!=prior).sum()),
        by_day={str(d):int((cancel&(day==d)).sum()) for d in np.unique(day)},
        **diff(ref,ref.indices(prior),ref.indices(pred))))
    return dict(veto=pred)
if __name__=='__main__':
    assert json.loads((ROOT/'results_v109/combined/choice.json').read_text())['sha256']==digest(ROOT/'v109/verify.py')
    write(OUT/'choice.json',choice())
