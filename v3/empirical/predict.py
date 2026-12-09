"""Inject prefix-trained empirical log odds into the frozen ranking model."""
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import Rows,V3,SELECT,save,standardize_by_query

def combined(group,baseline,delta):
    return standardize_by_query(group,baseline)+2.0*delta

def run(mode):
    rows=Rows(mode);base=np.load(V3/('baseline_'+mode+'.npy'));delta=np.load(HERE/('correction_'+mode+'.npy'))
    save(HERE/('pred_'+mode+'.npy'),combined(rows.group,base,delta).astype('float32'))
    if mode=='valid':
        day3=Rows('d3');delta=delta[day3.score_idx]
        for k in range(5):
            base=np.load(SELECT/('baseline_fold'+str(k)+'.npy'))
            save(HERE/('pred_fold'+str(k)+'.npy'),combined(day3.group,base,delta).astype('float32'))
if __name__=='__main__':run(sys.argv[1])
