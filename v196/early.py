"""Screen missing price preferences and returning-hour hypotheses on D0–2 only."""
from v194.common import analyze,np
from v196.history import side,circ,OUT

def study(r,b,a):
    d=side(b,a)
    i=d['pos']
    def fill(x):
        v=np.zeros(len(a))
        v[i]=x
        return v
    x=np.tanh(d['log']/.25)
    y=x*np.exp(-np.abs(d['log'])/1.)
    bal=d['balance']
    seen=d['seen']>0
    count=d['n']
    for name,use in [('observed',seen),('short',seen&(count<=32)),('long',seen&(count>32)),
                     ('old',seen&(d['elapsed']>=48)),('multi',d['seen']>1),('constrained',(np.abs(bal)>=.1))]:
        for label,sig in [('tilt',x*np.sign(bal)),('tiltNear',y*np.sign(bal)),('scale',x*np.clip(bal/.1,-1,1)),
                          ('logscale',x*np.tanh(bal*np.sqrt(count))),('low',x*(bal>0)),('high',x*(bal<0)),
                          ('match',np.where(x==0,1.,0.))]:
            r.add(name+'_'+label,fill(sig*use))
    for name,use in [('all',count>0),('unseen',~seen),('seen',seen),('sparse',count<=8),
                     ('activity',count>=16),('older',d['elapsed']>=48)]:
        for label,sig in [('scarce',x*d['bias']),('prob',x*d['weighted']),('near',y*d['bias']),
                          ('cheap',x*np.minimum(d['bias'],0)),('high',x*np.maximum(d['bias'],0)),
                          ('gap',x*(d['weighted']-d['bias']))]:
            r.add(name+'_'+label,fill(sig*use))
    d=circ(a)
    h=d['h'];ph=d['phase'];use=d['obs']&(h>=12)
    repeat=a[:,8]>=2
    for name,sub in [('day',use),('recent',use&(h<48)),('old',use&(h>=48)),('single',use&~repeat),('repeat',use&repeat)]:
        r.bins(name+'_phase',ph,sub,[.5,1,2,3,4,6,9])
        for label,sig in [('tight',ph<=1),('loose',ph<=3),('delta',ph<=2),
                          ('cos',np.cos(ph/12.*np.pi)),('late',ph>=6)]:
            r.add(name+'_'+label,sub*sig)
if __name__=='__main__':analyze(OUT,study,15)
