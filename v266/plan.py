"""Freeze the transfer hypothesis and all ranking inputs before observing its outcomes."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_v266"
PAIRS = ((1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (1, 4))
V6_SEEDS = (20262, 67031, 67049)
SEEDS = (203101, 203102, 203103)
NAMES = ("combined", "random", "review", "joint", "allow")
CONTRASTS = (("random", "combined"), ("review", "combined"),
             ("joint", "review"), ("allow", "joint"), ("allow", "review"),
             ("allow", "random"), ("allow", "combined"))
SOURCES = (
    "v259/archive.py", "v259/measure.py", "v252/warp.py", "v253/fit.py",
    "v254/rescore.py", "v254/stability.py", "v203/data.py", "v203/model.py",
    "v203/train.py", "v203/check.py", "v222/guard.py", "v258/rule.py",
    "v258/predict.py", "v263/stack.py", "v263/decision.py", "v241/rescore.py",
    "v6/tiny.py", "v67/bag.py", "v266/plan.py", "v266/attention.py",
    "v266/contacts.py", "v266/stages.py", "v266/measure.py", "v266/transfer.py",
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def spec():
    return dict(
        primary="allow minus V259 combined. No selection, no thresholds or weight changes.",
        base="V224 memory then V240 demand and V235 penalty on the simplified historical base",
        random="V254 on combined, three augmented networks averaged over two pCTR scales. "
               "Apply existing .04 two-of-three adjacent order at positions 4-10.",
        review="V258 review of V240 using V6 probabilities before the same V235 penalty",
        joint="Apply the same V254 vote to review instead of combined",
        allow="Keep joint if any of three V6 seeds expects no loss of discounted contacts. "
              "Otherwise retain review. Use the existing tolerance of 1e-15.",
        chronology="For h training days use only D0 to D(h-1) for fitting. "
                   "V252 uses each evaluation day's unlabeled impression distribution separately. "
                   "All dates were explored before this transfer check.",
        comparisons=[list(p) for p in CONTRASTS],
        seeds=list(SEEDS), v6_seeds=list(V6_SEEDS),
        splits=[dict(history=list(range(h)), skipped=list(range(h, d)), day=d) for h, d in PAIRS],
        checks="Separate dates and within-gap pooling. Cluster by day and component. "
               "Report contact movement, direct gains, and leave one/five best queries out.",
        source={p: sha(ROOT / p) for p in SOURCES},
        baseline_sha256=sha(ROOT / "results_v259/receipt.json"))


def freeze(create=False):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    file = OUT / "frozen.json"
    config = spec()
    if create and not file.exists():
        OUT.mkdir(exist_ok=True, parents=True)
        save(file, config)
    if read(file) != config:
        raise RuntimeError("Source or design changed after registration")
    return sha(file)


if __name__ == "__main__":
    print("V266 frozen", freeze(create=True))
