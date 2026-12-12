"""Separate standalone gains from changes to the V109 stack."""
from v120.train import OUT,ROOT,write,np,SPEC
from v109.verify import OUT as V109,forecasts,heads,swap,anchor,predict,blend_scores,run
from v111.contacts import against
from v112.verify import actions
import pandas as pd
NAMES=['student','veto','joint','blend']
class Trial:
    def __init__(self):self.parts=[]
    def __call__(self,b,a,base,v):
        z,w,w102=anchor(b,a,base,v)
        p=heads(b).mean(0)
        ref=swap(b,b.v12,[p],1)
        old=forecasts(b,V109).astype(float).prod(1)
        new=forecasts(b,OUT).astype(float).prod(1)
        d=b.d
        def admit(s,initial,after):
            motion=after-initial
            agree=np.add.reduceat(s*np.sign(motion),b.starts)>0
            return initial+np.repeat(agree,b.sizes)*motion
        def basic(s):
            delta=b.v12-ref
            veto=np.add.reduceat(s*(-np.sign(delta)),b.starts)<=0
            return w102+np.repeat(veto,b.sizes)*delta
        now=basic(old)
        if d.name=='0':
            np.testing.assert_array_equal(old,new)
            joint=blend=now
        else:
            ph=np.load(ROOT/'results_v9/text/phrase_train.npy',mmap_mode='r')[d.rows]
            earlier=predict(d.group,d.item,blend_scores(d.group,d.incumbent,new,.01),ph)
            after=swap(b,earlier,[p],1)
            blend=w102+(admit(old,earlier,after)-ref)
            joint=basic(np.sqrt(old*new))
        out=dict(v109=now,student=new,veto=basic(new),joint=joint,blend=blend,teacher_control=old)
        self.parts.extend(actions(b,out))
        return dict(v67=z,v81=w,v102=w102,**out)
if __name__=='__main__':
    fn=Trial()
    run('v120/verify.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    df=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(ROOT/'results_v109/individual/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(df.teacher_control,ref.loc[df.query_index,'tiny109'])
    df['difference']=df.student-df.teacher_control
    table=df.groupby('day')[['student','teacher_control','difference']].mean()
    for label,q in [('trained',df[df.day>0]),('all',df),('late',df[df.day>2]),('contacts',df[df.n_contacts>0])]:
        table.loc[label]=q[['student','teacher_control','difference']].mean()
    table.to_csv(OUT/'matched.csv')
    pd.DataFrame(fn.parts).to_csv(OUT/'actions.csv',index=False)
    print(table.to_string())
