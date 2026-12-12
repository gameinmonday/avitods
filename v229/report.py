"""Insert the matched model comparison in the common report, with pCTR and the V6 reference."""
from v229.matched import ROOT,Blocks,raw,SEEDS,predict,zscore,np,pd,Path,digest
from v210.against import paired,cold,trial,PreparedNDCG
from v9.fusion import tiny_scores
from v6.tiny import expected_gain
OUT=ROOT/'results_v229/families'
NAMES=['tree','net','blend','pctr','tiny']
SPEC=dict(primary='blend',source=digest(ROOT/'v229/matched.py'),
    design='Unweighted mean of the standardized primary logits of the seven V216 networks and the three V229 boosters. No upper ranking stages. The three systems share date splits and D0 text halves. Also show raw pCTR and the historical small model, which uses its own original splits.')
def score(d,p,ref,b,gap=False):
    day=int(b.d.name);h=1 if gap else min(day,3)
    x=predict(d,day,h)
    y=np.stack([raw(d,seed,day,h) for seed in SEEDS]).astype(float).mean(0)
    z=.5*zscore(b,x)+.5*zscore(b,y)
    if gap:
        location=Path('/tmp/gap98')
        np.testing.assert_array_equal(b.d.rows,np.load(location/'provenance/test_rows.npy'))
        tiny=expected_gain(np.load(location/'gap_networks/20262.npy'))
    else:tiny=tiny_scores(b.d)
    pred=dict(tree=x,net=y,blend=z,pctr=p[b.d.rows],tiny=tiny)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    for k in ('tree','net','blend'):
        assert abs(m.mean(pred[k])-ref.at['gap' if gap else b.d.name,k])<1e-14
    return pred
if __name__=='__main__':
    d=Blocks('train')
    p=pd.read_csv(ROOT/'data/train.csv.gz',usecols=['pctr'],dtype={'pctr':'float64'}).pctr.to_numpy()
    np.testing.assert_array_equal(p.astype('float32'),np.load(ROOT/'cache/X_train.npy',mmap_mode='r')[:,0])
    ref=pd.read_csv(OUT.parent/'families.csv').set_index('period')
    trial('v229/report.py',SPEC,OUT,lambda b,a,z:score(d,p,ref,b),NAMES)
    paired(OUT,NAMES)
    cold(OUT,lambda b,a,s:score(d,p,ref,b,True))
    t=pd.read_csv(OUT/'vs_v209.csv')
    for k,v in [('pctr',.27485687544008103),('tiny',.29214365537328973)]:
        assert abs(t.loc[(t.period=='all')&(t.model==k),'candidate'].item()-v)<1e-14
