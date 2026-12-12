"""Price bunching inferred per slate. Leave the offer out when estimating local quote precision."""
from v186.context import ROOT,np,pd
OUT=ROOT/'results_v220/boundaries'
def nearby(x):
    # Ratios to points on a 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7.5 decade grid.
    nice=np.array([a*10.**p for p in range(-1,13) for a in [1,1.5,2,2.5,3,4,5,6,7.5]])
    x=np.nan_to_num(x.astype(float),nan=.5).clip(.5,1.e11)
    idx=nice.searchsorted(x)
    lower=nice[idx-1];upper=nice[idx]
    return np.where(np.square(x)<lower*upper,lower,upper),upper
def values(b,a):
    price,v,n,m=(a[:,j].astype(float) for j in (1,8,9,13))
    regular=(v==0)&(price>=10.)
    known=regular&(n>=3)&(m>=10.)
    personal,budget=nearby(m)
    relative,up=nearby(price)
    p=price.clip(1.)
    def total(x):return np.repeat(np.add.reduceat(x,b.starts),b.sizes)
    common=total(price>=10.)-(price>=10.).astype(float)
    step=np.zeros(len(price));precision=np.zeros(len(price))
    for k in (1.,5.,10.,50.,100.,500.,1000.,5000.,10000.,50000.,100000.):
        exact=(price>=10.)&(price%k==0)
        share=(total(exact.astype(int))-exact)/np.maximum(1,common)
        step=np.where(share>=.55,k,step)
        precision=np.where(exact,k,precision)
    step=np.maximum(1.,step)
    base=(common>=6)&regular&(step>=10.)
    y=(price%step)/step
    valid=known&(m%step==0)&(step>=10.)
    grid={
        'exact':regular&(price==relative),
        'below':regular&(price<relative)&(price>=relative*.95),
        'above':regular&(price>relative)&(price<=relative*1.05),
        '99':regular&(price%100==99),
        '90':regular&(price%100==90),
        'coarse':base&(precision>=step),
        'different':base&(precision<step),
        'tick_low':base&(y>=.80),
        'tick_high':base&(y>0)&(y<=.2),
        'penny':base&(price%step==step-1),
        'plus_one':base&(price%step==1),
        'budget_round':known&(m==personal)&(price==m),
        'budget_upper':known&(m!=budget)&(price==budget),
        'budget_lower_near':known&(price<budget)&(price>=budget*.90),
        'budget_upper_near':known&(price>budget)&(price<=budget*1.10),
        'personal_tick':valid&(y==0),
        'personal_odd':valid&(y!=0),
        'personal_jump':known&(price>=budget*.9)&(price<=budget*1.1)&(price!=budget),
        'large_tick':regular&(precision/p>=.05),
        'zero':(v==0)&(price==0),
        'one':(v==0)&(price==1),
    }
    trusted=known&(m!=budget)&(m>=.8*budget)
    for k,cond in [('near',trusted),('round',known&(m==budget)),('many',known&(n>=50)),('short',known&(n<10))]:
        for tag in ['budget_lower_near','budget_upper_near','budget_upper']:
            grid[k+'_'+tag]=grid[tag]&cond
    grid['border']=grid['budget_lower_near'].astype(float)-grid['budget_upper_near']
    grid['near_border']=grid['border']*trusted
    grid['price_border']=grid['below'].astype(float)-grid['above']
    grid['tick_border']=grid['tick_low'].astype(float)-grid['tick_high']
    return grid
