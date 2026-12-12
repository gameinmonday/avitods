"""Examine title revisions, with or without simultaneous price changes, relative to V150."""
from v155.refresh import ROOT,OUT,HISTORY,np,write,trial,digest,current,against
NAMES=['revision','simultaneous','markdown']
SPEC=dict(primary='revision',anchor='V150 both',history=HISTORY,source=digest(ROOT/'v155/refresh.py'),
    hypothesis='A changing title may indicate that the item was edited after a prolonged failure to sell or replaced by a different offer. Price and title changing at once further erodes the usefulness of the item ID.',
    rule='For each item keep the last unambiguous earlier date in the archive and compare the entire title for equality. Lower score by .16 if changed, half this for an item viewed within seven days. Controls require a concurrent price change or add .10 if only price fell.',
    gate='D1–2, D3 with 3/5, D4, late, all, shifted all and late positive vs V150. Check stress and gap before export. Dates reused.')
def score(b,a,z):
    base=current(b,a,z)[0]
    v=np.load(OUT/'train.npy',mmap_mode='r')[b.d.rows]
    revised=(v&2)>0;price=(v&4)>0;lower=(v&16)>0
    delta=-.16*revised*np.where(a[:,8]>0,.5,1.)
    return dict(revision=base+delta,simultaneous=base+delta*price,markdown=base+.10*(lower&~revised))
if __name__=='__main__':
    trial('v155/trial.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
