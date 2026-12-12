"""Do movements of an offer relative to its common competitors predict excess utility?"""
from v194.common import analyze,np
from v195.drift import OUT,metrics

def study(r,b,a):
    d=metrics(b,a)
    i=d['pos'];same=d['repeat'];stable=d['aligned'];full=d['fraction']>=.9
    test=(~d['seen'])
    def fill(x):
        v=np.zeros(len(a))
        v[i]=x
        return v
    for name,sub in [('all',test),('same',same),('changed',~same),('match',stable),('weak',~stable),
                     ('near',same&full),('page',same&~full),('edit',~same&~full),('rapid',d['delay']<30),('deliberate',d['delay']>=30)]:
        use=sub&test
        r.add(name+'_level',fill(use))
        for key in ['residual','raw','shift','mu','standard','absolute','both_up','both_down','high','lost','new','swing']:
            if key=='residual':x=np.clip(d[key]/.1,-1,1)
            elif key=='raw':x=np.clip(d[key]/.1,-1,1)
            elif key=='mu':x=np.clip(d[key]/.1,-1,1)
            elif key=='shift':x=np.clip(d[key]*6,-1,1)
            elif key=='standard':x=np.clip(d[key],-1,1)
            elif key=='absolute':x=np.clip(np.abs(d['residual'])/.2,0,1)
            elif key=='both_up':x=(d['residual']>.03)&(d['shift']>0)
            elif key=='both_down':x=(d['residual']<-.03)&(d['shift']<0)
            elif key=='high':x=(d['rank']>=.8)&(d['then']>=.8)
            elif key=='lost':x=(d['rank']<.8)&(d['then']>=.8)
            elif key=='new':x=(d['rank']>=.8)&(d['then']<.8)
            elif key=='swing':x=d['scale']>.3
            r.add(name+'_'+key,fill(x*use))
        if name in ['same','changed']:
            for key,cut in [('residual',[-.5,-.2,-.08,-.03,-.01,.01,.03,.08,.2,.5]),
                            ('shift',[-.3,-.15,-.05,-.001,.001,.05,.15,.3]),
                            ('mu',[-.5,-.15,-.05,-.02,.02,.05,.15,.5]),
                            ('scale',[.01,.03,.05,.1,.15,.25,.5])]:
                r.bins(name+'_'+key,fill(d[key]),fill(use).astype(bool),cut)
if __name__=='__main__':analyze(OUT,study,28)
