"""Additional test comparison of the complete V142 and V109 scores."""
from v109.decision import np,pd,ROOT,KEYS,TYPES,PackingReference,diff,write,filehash
def main():
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    src=ROOT/'results_v109/decision/veto/scores.npy'
    dst=ROOT/'results_v142/decision/purpose/scores.npy'
    a,b=np.load(src),np.load(dst)
    changed=a!=b
    value=dict(v109=filehash(src),v142=filehash(dst),changed_scores=int(changed.sum()),affected_searches=int(np.unique(ref.groups[changed]).size),**diff(ref,ref.indices(a),ref.indices(b)))
    write(dst.parents[1]/'vs_v109.json',value)
    print(value)
if __name__=='__main__':main()
