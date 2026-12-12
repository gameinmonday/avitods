"""V225 scores, V235 shifts and the three frozen V6 contact estimates."""
from pathlib import Path
from v235.encode import read as descriptors
from v235.rules import shifts
from v233.base import ROOT, np, pd, read, dataset, verify, ANCHOR, PreparedNDCG
from v70.consensus import heads

OUT = ROOT / "results_v236/order"


def inputs(b,a,gap=False):
    if gap:
        root = Path("/tmp/gap98")
        np.testing.assert_array_equal(b.d.rows,np.load(root/"provenance/test_rows.npy"))
        prob = np.stack([np.load(root/f"gap_networks/{i}.npy") for i in (20262,67031,67049)])
    else:
        prob = heads(b)
    assert prob.shape == (3,len(a),3)
    np.testing.assert_allclose(prob.sum(2),1.,atol=2.e-6,rtol=0.)
    return shifts(b,a,descriptors(b)), prob[:,:,2].astype(float)
