from v201.sequence import OUT,signals,candidates,codes
from v200.evaluate import full
def run(b,a,base):
    return candidates(b,base,signals(b,a,codes()[b.d.rows]))
if __name__=='__main__':full(OUT,run)
