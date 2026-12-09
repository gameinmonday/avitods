"""Learn the expected change in NDCG from exchanging two nearby search results."""
import argparse
import json
import os
from pathlib import Path
import sys
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from v3.common import Rows,d3_metric,frozen, v2_columns
from evaluate import group_starts,standardize_by_query
OUT=HERE/'swap'
OUT.mkdir(exist_ok=True)
torch.set_num_threads(1)
D=1/np.log2(np.arange(2,15,dtype=float))
D[10:]=0.
L=np.array([i for i in range(10) for gap in (1,2,3) if i+gap<13])
R=np.array([i+gap for i in range(10) for gap in (1,2,3) if i+gap<13])

def features(r):
    names=['pctr_z','price_pct','item_age_days_pct','price_vs_user_logcat_median_7d',
           'seen_item','user_item_views_7d','user_item_hours_since_view',
           'user_history_present','user_logcat_view_share_7d','query_size']
    x=r.features('X',names)
    x[:,5]=np.log1p(np.minimum(x[:,5],10));x[:,6]=np.log1p(np.maximum(x[:,6],0))/4
    x[:,9]=np.log1p(x[:,9])-3.5
    txt=r.features('text',['txt_stem_query_coverage','txt_trigram_title_precision','txt_number_coverage'])
    z=v2_columns(r,frozen()['weights'])
    return np.ascontiguousarray(np.nan_to_num(np.c_[x,txt,*[z[name] for name in frozen()['weights']]],nan=-1.).clip(-4,4),dtype='float32')

def tables(r,score):
    start=group_starts(r.group)
    sizes=np.diff(np.r_[start,len(r.group)])
    ranking=np.lexsort((r.item,-score,r.group))
    top=ranking[np.minimum(start[:,None]+np.arange(13), (start+sizes-1)[:,None])]
    keep=R[None,:]<sizes[:,None]
    z=standardize_by_query(r.group,score).clip(-4,4)
    prob=np.exp(.8*z);prob/=np.repeat(np.add.reduceat(prob,start),sizes)
    return sizes,top,keep,z.astype('float32'),prob.astype('float32')

class Gain(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width*3,20),nn.Tanh(),nn.Dropout(.10),nn.Linear(20,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,a,b):
        d=b-a
        ctx=torch.cat([d.abs(),(a+b)*.5],dim=1)
        return .075*(self.net(torch.cat([d,ctx],dim=1))-self.net(torch.cat([-d,ctx],dim=1))).flatten()

def fit(x,r,base,metric,use):
    sizes,top,ok,z,prob=tables(r,base)
    q,j=np.nonzero(ok & use[:,None])
    a,b=top[q,L[j]],top[q,R[j]]
    target=(metric.y[b].astype(float)-metric.y[a])/metric.ideal[q]
    # The correction learns normalized gain. Each pair is weighted by its ranking discount change.
    prior=1.1*(prob[b]-prob[a])
    weights=.08+(D[L[j]]-D[R[j]])
    rng=np.random.default_rng(907)
    torch.manual_seed(907)
    X=torch.from_numpy(np.c_[x,z].astype('float32'))
    y=torch.from_numpy((target-prior).astype('float32'))
    w=torch.from_numpy(weights.astype('float32'))
    net=Gain(X.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.08)
    for _ in range(3):
        net.train()
        order=rng.permutation(len(a))
        for off in range(0,len(order),2048):
            idx=order[off:off+2048]
            hat=net(X[a[idx]],X[b[idx]])
            loss=(w[idx]*(hat-y[idx]).square()).sum()/w[idx].sum()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return net

def predict(net,x,r,base,collect=False):
    sizes,top,ok,z,prob=tables(r,base)
    q,j=np.nonzero(ok)
    a,b=top[q,L[j]],top[q,R[j]]
    X=torch.from_numpy(np.c_[x,z].astype('float32'))
    expected=np.zeros((len(sizes),len(L)),dtype='float32')
    net.eval()
    with torch.no_grad():
        for k in range(0,len(a),8192):
            sl=slice(k,k+8192)
            v=net(X[a[sl]],X[b[sl]]).numpy()+1.1*(prob[b[sl]]-prob[a[sl]])
            expected[q[sl],j[sl]]=v*(D[L[j[sl]]]-D[R[j[sl]]])
    # Select disjoint intervals with maximal total predicted gain, per query.
    values=np.zeros((len(sizes),14))
    choice=np.full((len(sizes),13),-1,dtype='int16')
    for pos in range(12,-1,-1):
        values[:,pos]=values[:,pos+1]
        for j in np.flatnonzero(L==pos):
            proposal=expected[:,j]+values[:,R[j]+1]
            improved=ok[:,j] & (proposal>values[:,pos]+1e-10)
            values[improved,pos]=proposal[improved];choice[improved,pos]=j
    dest=base.copy()
    cursor=np.zeros(len(sizes),dtype=np.int16)
    changed=0
    for pos in range(10):
        picked=np.flatnonzero((cursor==pos) & (choice[:,pos]>=0))
        cursor[cursor==pos]=pos+1
        if not len(picked):continue
        far=R[choice[picked,pos]]
        left,right=top[picked,pos],top[picked,far]
        dest[left],dest[right]=base[right],base[left]
        cursor[picked]=far+1;changed+=len(picked)
    if collect:print('planned pair exchanges',changed,'for',len(sizes),'searches',flush=True)
    return dest

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['validate','early','test'])
    args=parser.parse_args()
    src=ROOT/'v3'
    if args.stage=='validate':
        rows=Rows('d3');met,eligible,fold=d3_metric(rows);qfold=np.full(len(eligible),-1);qfold[eligible]=fold
        x=features(rows)
        for k in list(range(5))+[None]:
            base=(np.load(src/'selection/shortlist'/f'inc_fold{k}.npy') if k is not None
                  else rows.read_path(str(src/'final_valid.npy')))
            train=eligible if k is None else eligible & (qfold!=k)
            net=fit(x,rows,base,met,train)
            if k is not None:
                np.save(OUT/f'fold{k}.npy',predict(net,x,rows,base))
            else:torch.save(net.state_dict(),OUT/'frozen.pt')
        part='valid'
    else:part=args.stage
    rows=Rows(part);x=features(rows);net=Gain(x.shape[1]+1)
    net.load_state_dict(torch.load(OUT/'frozen.pt',weights_only=True))
    vals=predict(net,x,rows,rows.read_path(str(src/f'final_{part}.npy')),True)
    np.save(OUT/f'pred_{part}.npy',vals)
if __name__=='__main__':main()
