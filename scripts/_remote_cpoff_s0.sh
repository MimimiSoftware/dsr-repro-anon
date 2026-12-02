#!/bin/bash
# Rebuild the seed-0 CP-off control at exactly the joint pick (k=256, tau_DR=0.05,
# g_DR=20). The earlier gpub_s0_cpoff2_test.json used g_DR=40, which is not the
# joint pick, so it cannot be used as the paired control.
set -u
cd /root/dsr || exit 1
PY=python3
S=0
ST=64
NB=work/cpoff_s0_test_nb.npz
RUN=runs/teRDy_GDELT_public_seed${S}
if [ ! -f "$NB" ]; then
  $PY code/knn/dense_knn_gpu.py --data data/GDELT_public --runtime code/backbone \
    --run "$RUN" --split test --k 512 --q_stride $ST --stop_after_cache \
    --cache "$NB" --out work/cpoff_s0_test_scan.json 2>&1 | tail -3
fi
$PY code/knn/clean_eval.py --data data/GDELT_public --runtime code/backbone \
  --run "$RUN" --backbone TeRDy --rank 6000 --split test --filter auto \
  --nb "$NB" --q_stride $ST --configs 256:0.05 --arms dr --cp_g1 0 --dr_g2 20 \
  --cp_tau 30 --cp_beta 64 --cp_mode std --cp_norm rowsum --device cuda:0 \
  --label "gpub_s0_cpoff_joint" --out results/local/gpub_s0_cpoff_joint.json \
  2>&1 | tail -4
rm -f "$NB" work/cpoff_s0_test_scan.base.npz
echo "CPOFF_S0_DONE $(date -Is)"
