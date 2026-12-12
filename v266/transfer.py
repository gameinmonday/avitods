"""One sequential transfer audit. Only aggregate outputs survive the run."""
import argparse
import gc
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from v266.plan import ROOT, OUT, sha, freeze, save, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # v213.measure also reads the first positional argument for its exact D0 to D4 control.
    parser.add_argument("gap_root", nargs="?", type=Path, default=Path("/tmp/gap98"))
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "POLARS_MAX_THREADS"):
        os.environ[name] = "1"
    initial = freeze()
    default = "/dev/shm" if Path("/dev/shm").is_dir() else None
    with TemporaryDirectory(prefix="v266-", dir=os.environ.get("AVITO_266", default)) as temp:
        subprocess.run([sys.executable, "-Bu", "-m", "v266.attention", temp], cwd=ROOT, check=True)
        from v259 import archive as previous
        original = read(ROOT / "results_v259/receipt.json")
        # The temporary C++ compiler directory also belongs to this experiment.
        with patch.object(previous, "OUT", OUT):
            demand, history = previous.archive()
            penalty, digest = previous.penalties()
        assert history == original["archives"] and digest == original["penalty_sha256"]
        gc.collect()
        from v266.measure import run
        summary, effects, info = run(Path(temp), args.gap_root, demand, penalty)
    assert freeze() == initial
    summary.to_csv(OUT / "summary.csv", index=False)
    effects.to_csv(OUT / "effects.csv", index=False)
    outputs = {k: sha(OUT / k) for k in ("summary.csv", "effects.csv")}
    save(OUT / "receipt.json", dict(frozen=initial, outputs=outputs, **info))
    print(summary.round(9).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
