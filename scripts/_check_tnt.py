"""Numerical contract checks for the TNTComplEx backbone.

Run before spending any GPU time:  python3 scripts/_check_tnt.py
Five checks must pass; any failure means the retrieval keys would be wrong.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/backbone"))

from models import TNTComplEx, TCompoundE, TeRDy, build_backbone  # noqa: E402
from regularizers import OmegaTNT, N3, Lambda3  # noqa: E402

torch.manual_seed(0)
SIZES = (37, 12, 37, 9)          # |E|, |R| (inverse included), |E|, |T|
RANK = 8
N = 64

ok = True


def report(name, good, detail):
    global ok
    ok = ok and good
    print(("[PASS] " if good else "[FAIL] ") + name + " : " + detail)


facts = torch.stack([
    torch.randint(0, SIZES[0], (N,)),
    torch.randint(0, SIZES[1], (N,)),
    torch.randint(0, SIZES[0], (N,)),
    torch.randint(0, SIZES[3], (N,)),
], dim=1)

model = TNTComplEx(SIZES, RANK)

# 1) score() must equal get_queries() @ get_rhs()  (this is what the retrieval uses)
with torch.no_grad():
    direct = model.score(facts).squeeze(1)
    q = model.get_queries(facts)
    w = model.get_rhs(0, SIZES[0])
    via_qr = (q @ w).gather(1, facts[:, 2:3]).squeeze(1)
    err = float((direct - via_qr).abs().max())
report("score == get_queries @ get_rhs", err <= 1e-5, f"max|diff|={err:.3e}")

# 2) forward() prediction for the gold object must equal score()
with torch.no_grad():
    pred, factors, tvec = model(facts)
    gold = pred.gather(1, facts[:, 2:3]).squeeze(1)
    err2 = float((gold - direct).abs().max())
report("forward[gold] == score", err2 <= 1e-5, f"max|diff|={err2:.3e}")

# 3) regularisers finite and non-negative
with torch.no_grad():
    reg = OmegaTNT(0.01)(factors)
    lam = Lambda3(0.01)(tvec)
report("regularisers finite/non-negative",
       bool(torch.isfinite(reg)) and bool(torch.isfinite(lam)) and float(reg) >= 0 and float(lam) >= 0,
       f"Omega={float(reg):.6f} Lambda={float(lam):.6f}")

# 4) degenerate check: zeroing v^t must leave exactly the TComplEx term
with torch.no_grad():
    model.embeddings[1].weight.zero_()
    lhs = model.embeddings[0](facts[:, 0])
    rel = model.embeddings[2](facts[:, 1])
    rhs = model.embeddings[0](facts[:, 2])
    ar, ai = lhs[:, :RANK], lhs[:, RANK:]
    rr, ri = rel[:, :RANK], rel[:, RANK:]
    orr, oi = rhs[:, :RANK], rhs[:, RANK:]
    ref = (ar * rr * orr + ar * ri * oi + ai * rr * oi - ai * ri * orr).sum(1)
    got = model.score(facts).squeeze(1)
    err4 = float((ref - got).abs().max())
report("v^t=0 degenerates to TComplEx", err4 <= 1e-6, f"max|diff|={err4:.3e}")

# 5) one Adagrad step reduces the 1-vs-all loss on this toy batch
model = TNTComplEx(SIZES, RANK)
opt = torch.optim.Adagrad(model.parameters(), lr=0.1)
er, tt = OmegaTNT(0.01), Lambda3(0.01)
losses = []
for _ in range(20):
    pred, factors, tvec = model(facts)
    loss = torch.nn.functional.cross_entropy(pred, facts[:, 2]) + er(factors) + tt(tvec)
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses.append(float(loss))
report("20 Adagrad steps decrease loss", losses[-1] < losses[0],
       f"{losses[0]:.4f} -> {losses[-1]:.4f}")

# 6) factory returns the right classes
names = [type(build_backbone(n, SIZES, 4)).__name__ for n in ("TeRDy", "TCompoundE", "TNTComplEx")]
report("build_backbone dispatch", names == ["TeRDy", "TCompoundE", "TNTComplEx"], str(names))

print("\nRESULT:", "ALL PASS" if ok else "FAILURES PRESENT")
sys.exit(0 if ok else 1)
