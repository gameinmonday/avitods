"""Price precision of competing offers and the user's historical median."""
from v220.boundaries import values,OUT
from v210.against import current,zscore,paired,cold,rerank,middle,np,pd,ROOT,trial,write,digest
NAMES=['precision','personal','market','threshold','lower','full']
SPEC=dict(primary='precision',anchor='V209 joint',
    inputs={p:digest(ROOT/p) for p in ['v220/boundaries.py','v220/screen.py','v210/against.py']},
    diagnostic='On D0–2, top16 normalized utility relative to V209 was low for quotes not divisible by the typical quote unit of the other offers (z -3.55), particularly when the median of viewed prices is also divisible by it (z -3.38). Just above round thresholds it was also low (-2.09). All three residuals were negative separately on each day. Screen of 37 correlated hypotheses.',
    design='Largest unit on the sequence 1,5,10,50,...,100000 shared by at least 55% of other quotes >=10. Only unviewed offers costing >=10. Use units >=10. Subtract .04 for off-grid prices and .02 extra if the historical median is on the grid (personal excludes tiny histories). Freeze the V209 top-ten set. Controls separate effects and test prices within 5% above a round point, the band 4-10, or unrestricted ranking.',
    gate='D0–2, D3 (at least three parts), D4, normal and weighted late and all and D0→4 positive over V209. Check direct contacts. Reused dates.')
def effects(b,a):
    x=values(b,a)
    market=-.04*x['different']
    special=-.06*x['personal_odd']
    total=market-.02*(x['different']&x['personal_odd'])
    return dict(precision=total,personal=special,market=market,threshold=-.05*x['above'],lower=total,full=total)
def score(b,a,s):
    return {k:((s+v) if k=='full' else (middle if k=='lower' else rerank)(b,s,v)) for k,v in effects(b,a).items()}
if __name__=='__main__':
    trial('v220/rule.py',SPEC,OUT,lambda b,a,z:score(b,a,current(b,a,z)),NAMES)
    paired(OUT,NAMES)
    cold(OUT,score)
