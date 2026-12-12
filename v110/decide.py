"""Let conditional IDCG estimates decide a ballot tie at the cutoff, requiring full support."""
from v109.verify import utility,heads,swap,ROOT,anchor,run,write,np
OUT=ROOT/'results_v110/decide'
NAMES=['tie','rescue','oppose','blend']
SPEC=dict(anchor='V102 different',primary='tie',
    plan='V85,107,108,109 averaged 0.300228 standalone. Only on slates left unchanged by the V67 cutoff, use their common preference to break a tie of exactly four to four in the V3 ballots. Require original mean micro probabilities to increase on both heads. No score margin tuning. Preserve the V67 choices for all other slates.',
    controls='Require >=5 votes instead if the mean V6 vote was insufficient, veto unchanged V67 edits only on unanimous disagreement, or replace 1 percent by the mean normalized predictions. The first two rules may make one change at the cutoff. Keep the later V102 residuals.',
    gate='Positive early, D3 including at least 3 folds, D4, late, all, shifted late and shifted all vs V102; then both thinned shift tests.')
def decisions(b,q,gains):
    x=b.v12;d=b.d
    original=swap(b,x,[q],1)
    changed=np.logical_or.reduceat(original!=x,b.starts)
    start=b.order
    s=x[start];groups=d.group[start]
    eq=(groups[1:]==groups[:-1])&(s[1:]==s[:-1])
    ties=np.r_[False,eq]|np.r_[eq,False]
    choice={k:original.copy() for k in ['tie','rescue']}
    best={k:np.full(len(b.starts),-1.) for k in choice}
    col={k:np.full(len(b.starts),-1) for k in choice}
    y=gains.mean(0)
    for j in (10,11):
        t=np.flatnonzero((b.sizes>j)&~changed)
        a=b.starts[t]+9;c=b.starts[t]+j
        i,r=start[a],start[c]
        v=(d.raw[r]>d.raw[i]).sum(1)
        orig=(q[r,2]>q[i,2])&(q[r,1]+q[r,2]>q[i,1]+q[i,2])
        ok=~ties[a]&~ties[c]&((x[i]-x[r])<=.25)&(gains[:,r]>gains[:,i]).all(axis=0)
        for k,mask in [('tie',(v==4)&orig),('rescue',(v>=5)&~orig)]:
            take=ok&mask&(y[r]-y[i]>best[k][t])
            col[k][t[take]]=r[take]
            best[k][t[take]]=(y[r]-y[i])[take]
    for k,ix in col.items():
        active=ix>=0;i=start[b.starts[active]+9];r=ix[active]
        choice[k][i]=x[r];choice[k][r]=x[i]
        assert not changed[active].any()
    against=np.add.reduceat(gains*np.sign(original-x),b.starts,axis=1)
    veto=changed&np.all(against<0,axis=0)
    choice['oppose']=np.where(np.repeat(veto,b.sizes),x,original)
    return choice,original
def variants(b,a,base,v):
    from evaluate import blend_scores
    from v12.text_margin import predict
    z,w,w102=anchor(b,a,base,v)
    probs=heads(b).mean(0)
    gains=np.stack(list(utility(b).values()))
    choices,original=decisions(b,probs,gains)
    phrase=np.load(ROOT/'results_v9/text/phrase_train.npy',mmap_mode='r')[b.d.rows]
    mix=blend_scores(b.d.group,b.d.incumbent,gains.mean(0),.01)
    choices['blend']=swap(b,predict(b.d.group,b.d.item,mix,phrase),[probs],1)
    write(OUT/f'coverage_{b.d.name}.json',{k:int(np.logical_or.reduceat(x!=original,b.starts).sum()) for k,x in choices.items()})
    return dict(v67=z,v81=w,v102=w102,**{k:w102+(x-original) for k,x in choices.items()})
if __name__=='__main__':run('v110/decide.py',SPEC,variants,OUT,NAMES)
