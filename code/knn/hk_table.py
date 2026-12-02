"""Emit a complete H@1/H@3/H@10 table from the rank dumps.

Usage:  python hk_table.py <ranks_dir> [--server-prefix]
Every dump is an npz with (at least) `base` and `fused` arrays of ranks,
optionally `lam`/`gamma` metadata. We report both, plus the delta in points.
"""
import json
import pathlib
import sys

import numpy as np

D = pathlib.Path(sys.argv[1])
SPEC = [
    # (label, file, note)
    ("ICEWS14 / TeRDy r6000 · seed0", "resid14_s0_test_ranks.npz", ""),
    ("ICEWS14 / TeRDy r6000 · seed1", "resid14_s1_test_ranks.npz", ""),
    ("ICEWS14 / TeRDy r6000 · seed2", "resid_ICEWS14_s2_test_ranks.npz", ""),
    ("ICEWS05-15 / TeRDy r8000 · seed0", "resid_ICEWS05-15_s0_test_ranks.npz", ""),
    ("ICEWS05-15 / TeRDy r8000 · seed1", "resid_ICEWS05-15_s1_test_ranks.npz", ""),
    ("ICEWS05-15 / TeRDy r8000 · seed2", "resid_ICEWS05-15_s2_test_ranks.npz", ""),
    ("ICEWS14 / TeRDy r14000 · seed0", "resid_r14_s0_test_ranks.npz", ""),
    ("GDELT 公开 · seed0 (1.56%)", "GDELTpub_s0_test_tau05_ranks.npz", "子采样"),
    ("GDELT 公开 · seed1 (1.56%)", "GDELTpub_s1_test_ranks.npz", "子采样"),
    ("GDELT 公开 · seed2 (1.56%)", "GDELTpub_s2_test_ranks.npz", "子采样"),
    ("GDELT 公开 · 全量 TEST", "GDELTpub_full_s0_test_ranks.npz", "683,922 方向"),
    ("ICEWS14 / TCompoundE · seed0", "TCEresid_ICEWS14_s0_test_ranks.npz", ""),
    ("ICEWS14 / TCompoundE · seed1", "TCEresid_ICEWS14_s1_test_ranks.npz", ""),
    ("ICEWS14 / TCompoundE · seed2", "TCEresid_ICEWS14_s2_test_ranks.npz", ""),
    ("ICEWS05-15 / TCompoundE · seed0", "TCEresid_ICEWS05-15_s0_test_ranks.npz", ""),
    ("ICEWS05-15 / TCompoundE · seed1", "TCEresid_ICEWS05-15_s1_test_ranks.npz", ""),
    ("ICEWS05-15 / TCompoundE · seed2", "TCEresid_ICEWS05-15_s2_test_ranks.npz", ""),
    ("GDELT D-clean / TeRDy · seed1 (stride32)", "GDELT_seed1_test_s32_real_ranks.npz", "子采样"),
    ("GDELT D-clean / TeRDy · seed2 (stride32)", "GDELT_seed2_test_s32_real_ranks.npz", "子采样"),
    ("GDELT D-clean / TCompoundE · seed0 (stride16)", "GDELT_tce_s0_test_ranks.npz", "子采样"),
]


def metrics(r):
    r = np.asarray(r, dtype=np.int64).ravel()
    n = r.size
    return (1.0 / r).mean(), (r <= 1).mean(), (r <= 3).mean(), (r <= 10).mean()


COMPACT = "--compact" in sys.argv

if COMPACT:
    print("| 行 | MRR 骨干 | MRR +DR | H@1 骨干→+DR | H@3 骨干→+DR | H@10 骨干→+DR |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, fname, note in SPEC:
        p2 = D / fname
        if not p2.exists():
            continue
        z = np.load(p2, allow_pickle=True)
        if not {"base", "fused"} <= set(z.files):
            continue
        mb = metrics(z["base"]); mf = metrics(z["fused"])
        print(f"| {label}{(' ' + note) if note else ''} | {mb[0]:.6f} | **{mf[0]:.6f}** | "
              f"{mb[1]:.4f}→{mf[1]:.4f} | {mb[2]:.4f}→{mf[2]:.4f} | {mb[3]:.4f}→{mf[3]:.4f} |")
    raise SystemExit(0)

print("| 行 | 状态 | MRR | H@1 | H@3 | H@10 | n |")
print("|---|---|---:|---:|---:|---:|---:|")
missing = []
for label, fname, note in SPEC:
    p = D / fname
    if not p.exists():
        missing.append(fname)
        continue
    z = np.load(p, allow_pickle=True)
    keys = set(z.files)
    if "base" not in keys or "fused" not in keys:
        missing.append(f"{fname} (keys={sorted(keys)})")
        continue
    b, f = z["base"], z["fused"]
    mb = metrics(b)
    mf = metrics(f)
    print(f"| {label} | 骨干 | {mb[0]:.6f} | {mb[1]:.4f} | {mb[2]:.4f} | {mb[3]:.4f} | {b.size} |")
    print(f"| {label} | +DR | **{mf[0]:.6f}** | {mf[1]:.4f} | {mf[2]:.4f} | {mf[3]:.4f} | {f.size} |")
    print(f"| | $\\Delta$ | {mf[0]-mb[0]:+.6f} | {mf[1]-mb[1]:+.4f} | {mf[2]-mb[2]:+.4f} | {mf[3]-mb[3]:+.4f} | {note} |")

if missing:
    print("\nMISSING:")
    for m in missing:
        print(" ", m)
