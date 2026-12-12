"""Does the daily component of listing age capture remaining differences in relevance?"""
from v186.context import current,against,trial,ROOT,np,pd,write,digest
from v189.rhythm import rhythm,OUT
NAMES=['elapsed','relative','mid']
SPEC=dict(primary='elapsed',anchor='V183 expensive',sources={p:digest(ROOT/p) for p in ('v186/context.py','v189/rhythm.py')},
          study='D0–2 score residuals negative for the daily sine component at 2 to 30 days and the pooled group 2+ days, negative for the relative daily phase of older items. Absolute values of z around 2, exploratory. Relative phase uses the circular mean of all other publication ages within one slate. Offset of three hours is a proxy as in V49.',
          terms='Unseen items only, 8+ candidates. Subtract .025 times the sine of the elapsed age over two days. Controls use the relative phase for age above 30 days, or elapsed phase with .04 only between 2 and 30 days.',
          gate='Positive early, D3 with 3/5 parts, D4, late, overall, weighted late and all vs V183. Check direct contacts, time gap and missing histories before adoption.')
def changes(b,a):
    r=rhythm(b,a)
    age=a[:,2].astype(float)-.125
    active=(a[:,8]==0)&(a[:,15]>=8)&(age>=2)
    return dict(elapsed=-.025*r['sine']*active,relative=-.025*r['phase']*active*(age>=30),mid=-.04*r['sine']*active*(age<30))
def score(b,a,z):
    base=current(b,a,z)[0]
    return {k:base+v for k,v in changes(b,a).items()}
if __name__=='__main__':
    trial('v189/cycle.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
