"""Do buyers who inspected a listing immediately after publication prefer new alternatives?"""
from v82.protect import ROOT,baseline,write,changes,np,evaluate
OUT=ROOT/'results_v84/early_view'
NAMES=['early_view','repeat','replacement']
SPEC={'primary':'early_view','anchor':'V81 two_days',
 'motivation':'On visible past views, listing age in hours minus time since the latest recorded view has a 3h lower bound. Approximate how long the listing had been present at that view. The three hour offset is a proxy, with no use of absolute timestamps.',
 'rule':'If a known item was last viewed very soon after its publication, increase the score of other recently posted, unseen listings in this same slate, with a larger increase for listings published after that old view. Give a smaller bonus on the item itself for a repeated view. Max 0.16. Use elapsed times supplied in the row. No cross-slate matching.',
 'controls':'Repeat bonus alone or unseen alternative alone. No test-day information.',
 'gate':'Require positive early, both late days, at least 3/5 D3 folds and positive late and total both raw and shifted vs V81 two_days.'}
def updates(b,a):
    age=np.maximum(0.,24*a[:,2].astype(float)-3)
    viewed=np.nan_to_num(a[:,10].astype(float),nan=-999.)
    known=(a[:,8]>0)&(viewed>=0)
    speed=np.maximum(0.,age-viewed)
    fast=known*np.exp(-speed/24.)*np.exp(-np.maximum(0,viewed)/120.)
    extreme=np.repeat(np.maximum.reduceat(fast,b.starts),b.sizes)
    prior=np.repeat(np.maximum.reduceat(np.where(fast==extreme,viewed,0),b.starts),b.sizes)
    rep=.12*fast*np.where(a[:,8]>=2,1.,.60)
    unseen=.16*extreme*np.exp(-age/48.)*(a[:,8]==0)*np.where(age<prior,1.,.45)
    return rep,unseen
def variants(b,a,base,v):
    z,_=baseline(b,a,base,v)
    w=z+changes(b.d.group,a)[0]['two_days']
    rep,unseen=updates(b,a)
    write(OUT/f'coverage_{b.d.name}.json',dict(source_items=int((rep>.01).sum()),alternatives=int((unseen>.01).sum())))
    return dict(v67=z,v81=w,early_view=w+rep+unseen,repeat=w+rep,replacement=w+unseen)
if __name__=='__main__':evaluate('v84/early_view.py',SPEC,variants,OUT,NAMES)
