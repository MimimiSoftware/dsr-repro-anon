#!/usr/bin/env bash
# D-clean GDELT, FULL TEST (504,718 directions) / FULL VALID (494,544), q_stride=1.
# Five arms with the SAME protocol as tab:clean: every arm independently argmax on VALID-1,
# TEST re-uses the frozen pick.  Two backbones, seed0 only (tab:clean is seed0).
set -u
cd /root/dsr || exit 1
PY=python3
ST=1

run_backbone () {
  local BB="$1" RUN="$2" RANK="$3" TAG="$4"
  for SP in valid test; do
    NB=work/dcf_${TAG}_${SP}_nb.npz
    echo "=== ${TAG} ${SP} scan $(date -Is) ==="
    $PY code/knn/dense_knn_gpu.py \
      --data data/GDELT --runtime code/backbone --run "$RUN" \
      --split $SP --k 512 --q_stride $ST --stop_after_cache \
      --cache $NB --out work/dcf_${TAG}_${SP}_scan.json 2>&1 | tail -4
    if [ ! -f "$NB" ]; then echo "FATAL: cache $NB missing"; return 1; fi

    echo "=== ${TAG} ${SP} eval $(date -Is) ==="
    if [ "$SP" = "valid" ]; then
      $PY code/knn/clean_eval.py \
        --data data/GDELT --runtime code/backbone --run "$RUN" \
        --backbone "$BB" --rank "$RANK" --split valid --nb $NB --q_stride $ST \
        --configs 128:0.1,256:0.1,512:0.1 \
        --cp_g1 0,0.002,0.005,0.02,0.1,0.5,2,5 \
        --dr_g2 0,0.1,0.2,0.3,1,3,10,40 \
        --cp_tau 30 --cp_beta 64 --cp_mode std --cp_norm rowsum \
        --device cuda:0 --out results/local/dclean_full/${TAG}_valid.json 2>&1 | tail -8
    else
      $PY code/knn/clean_eval.py \
        --data data/GDELT --runtime code/backbone --run "$RUN" \
        --backbone "$BB" --rank "$RANK" --split test --nb $NB --q_stride $ST \
        --picks results/local/dclean_full/${TAG}_valid.json \
        --cp_tau 30 --cp_beta 64 --cp_mode std --cp_norm rowsum \
        --device cuda:0 --dump_ranks \
        --out results/local/dclean_full/${TAG}_test.json 2>&1 | tail -8
      # pure retrieval on the same frozen (k, tau) as the picked pure arm
      $PY code/knn/knn_only.py \
        --data data/GDELT --nb $NB --split test --q_stride $ST \
        --configs 128:0.1,256:0.1,512:0.1 \
        --out results/local/dclean_full/${TAG}_test_pure.json 2>&1 | tail -4
    fi
    rm -f $NB work/dcf_${TAG}_${SP}_scan.base.npz
    echo "=== ${TAG} ${SP} done $(date -Is) ==="; df -h / | tail -1
  done
}

mkdir -p results/local/dclean_full
run_backbone TeRDy      runs/TeRDy_GDELT_seed0       6000 TeRDy
echo "DCF_TEARDY_DONE $(date -Is)"
run_backbone TCompoundE runs/tcompounde_GDELT_seed0  2000 TCE
echo "DCF_DONE $(date -Is)"
