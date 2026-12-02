#!/usr/bin/env bash
# Five-arm re-run on the paper-HP TCompoundE backbones.
#
# For every (variant, seed) this reproduces exactly the protocol of the tables:
#   backbone  : the new checkpoint itself
#   +CP       : CP prior only (g_DR = 0)
#   +DR       : dense-kNN retrieval only (g_CP = 0)
#   DSR       : both sources, joint grid
#   pure      : retrieval score only (knn_only.py, no backbone term)
# plus the shuffled-value control arm and the per-query rank dump used later for
# H@k / bucket / agreement tables (no extra GPU needed for those).
#
# Usage:
#   VARIANTS="ICEWS14 ICEWS05-15" SEEDS="0 1 2" bash scripts/_remote_five_arms.sh
#   VARIANTS="GDELT_DCLEAN" SEEDS="0 1 2" bash scripts/_remote_five_arms.sh
#   VARIANTS="GDELT_PUB" SEEDS="0 1 2" bash scripts/_remote_five_arms.sh
set -uo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python3}"
SEEDS="${SEEDS:-0 1 2}"
VARIANTS="${VARIANTS:-ICEWS14 ICEWS05-15 GDELT_DCLEAN GDELT_PUB}"
OUT="results/local/tce_paper"
KMAX=512
# Per-variant retrieval search space. The ICEWS datasets favour a smaller tau, so
# tau=0.05 must be in the grid for them; GDELT does not (tau=0.1 wins there).
CONFIGS_ICEWS="128:0.05,256:0.05,512:0.05,128:0.1,256:0.1,512:0.1"
CONFIGS_GDELT="128:0.1,256:0.1,512:0.1,512:0.05"
CP_G1="0,0.002,0.005,0.02,0.1,0.5,2,5"
DR_G2="0,0.1,0.2,0.3,1,3,10,40"
mkdir -p "$OUT" work

die() { echo "FAIL: $*"; exit 3; }

conf() {
  case "$1" in
    ICEWS14)      D=data/ICEWS14;      STEM=tcompounde_paper_ICEWS14;      R=6000; QS=1; CFG="$CONFIGS_ICEWS"; BB=TCompoundE ;;
    ICEWS05-15)   D=data/ICEWS05-15;   STEM=tcompounde_paper_ICEWS05-15;   R=8000; QS=1; CFG="$CONFIGS_ICEWS"; BB=TCompoundE ;;
    GDELT_DCLEAN) D=data/GDELT;        STEM=tcompounde_paper_GDELTdclean;  R=6000; QS=1; CFG="$CONFIGS_GDELT"; BB=TCompoundE ;;
    GDELT_PUB)    D=data/GDELT_public; STEM=tcompounde_paper_GDELTpub;     R=6000; QS=1; CFG="$CONFIGS_GDELT"; BB=TCompoundE ;;
    ICEWS14_R4000)    D=data/ICEWS14;    STEM=tcompounde_ICEWS14_r4000;    R=4000; QS=1; CFG="$CONFIGS_ICEWS"; BB=TCompoundE ;;
    ICEWS05-15_R4000) D=data/ICEWS05-15; STEM=tcompounde_ICEWS05-15_r4000; R=4000; QS=1; CFG="$CONFIGS_ICEWS"; BB=TCompoundE ;;
    TNT_ICEWS14) D=data/ICEWS14; STEM=tntcomplex_ICEWS14; R=6000; QS=1; CFG="$CONFIGS_ICEWS"; BB=TNTComplEx ;;
    TNT_ICEWS05-15) D=data/ICEWS05-15; STEM=tntcomplex_ICEWS05-15; R=8000; QS=1; CFG="$CONFIGS_ICEWS"; BB=TNTComplEx ;;
    TNT_GDELT_PUB) D=data/GDELT_public; STEM=tntcomplex_GDELTpub; R=6000; QS=1; CFG="$CONFIGS_GDELT"; BB=TNTComplEx ;;
    TNT_GDELT_DCLEAN) D=data/GDELT; STEM=tntcomplex_GDELTdclean; R=6000; QS=1; CFG="$CONFIGS_GDELT"; BB=TNTComplEx ;;
    *) die "unknown variant $1" ;;
  esac
}

for V in $VARIANTS; do
  conf "$V"
  for S in $SEEDS; do
    RUN="runs/${STEM}_seed${S}"
    [ -f "$RUN/best.pt" ] || die "missing $RUN/best.pt (train first)"
    [ -f "$RUN/config.json" ] || die "missing $RUN/config.json"
    TAG="${V}_s${S}"
    NV="work/fa_${TAG}_valid_nb.npz"
    NT="work/fa_${TAG}_test_nb.npz"
    echo "=== $TAG start $(date -Iseconds) | data=$D run=$RUN rank=$R ==="

    for SP in valid test; do
      NB="work/fa_${TAG}_${SP}_nb.npz"
      if [ ! -f "$NB" ]; then
        echo "[cache] $TAG $SP"
        "$PY" code/knn/dense_knn_gpu.py \
          --data "$D" --runtime code/backbone --run "$RUN" --split "$SP" \
          --k "$KMAX" --q_stride "$QS" --store-chunk "${STORE_CHUNK:-20000}" --q-chunk 4096 \
          --stop_after_cache --cache "$NB" \
          --out "work/fa_${TAG}_${SP}_scan.json" || die "cache $TAG $SP"
      fi
      [ -f "$NB" ] || die "cache missing $TAG $SP"
    done

    echo "[valid-grid] $TAG"
    "$PY" code/knn/clean_eval.py \
      --data "$D" --runtime code/backbone --run "$RUN" \
      --backbone "$BB" --rank "$R" --split valid --nb "$NV" --q_stride "$QS" \
      --configs "$CFG" --cp_g1 "$CP_G1" --dr_g2 "$DR_G2" \
      --cp_tau 30 --cp_beta 64 --cp_mode std --cp_norm rowsum \
      --label "${TAG}_valid" --out "$OUT/${TAG}_valid.json" || die "valid $TAG"
    [ -f "$OUT/${TAG}_valid.json" ] || die "no valid json $TAG"

    echo "[test] $TAG"
    "$PY" code/knn/clean_eval.py \
      --data "$D" --runtime code/backbone --run "$RUN" \
      --backbone "$BB" --rank "$R" --split test --nb "$NT" --q_stride "$QS" \
      --picks "$OUT/${TAG}_valid.json" --dump_ranks \
      --label "${TAG}_test" --out "$OUT/${TAG}_test.json" || die "test $TAG"

    echo "[shuffled] $TAG"
    "$PY" code/knn/clean_eval.py \
      --data "$D" --runtime code/backbone --run "$RUN" \
      --backbone "$BB" --rank "$R" --split test --nb "$NT" --q_stride "$QS" \
      --picks "$OUT/${TAG}_valid.json" --shuffle_values \
      --label "${TAG}_test_shuffled" --out "$OUT/${TAG}_test_shuffled.json" || die "shuffled $TAG"

    echo "[pure] $TAG"
    "$PY" code/knn/knn_only.py \
      --data "$D" --split test --nb "$NT" --q_stride "$QS" \
      --configs "$CFG" --out "$OUT/${TAG}_test_pure.json" || die "pure $TAG"

    rm -f "$NV" "$NT" work/fa_${TAG}_valid_scan.base.npz work/fa_${TAG}_test_scan.base.npz
    df -h / | tail -1
    echo "[done] $TAG $(date -Iseconds)"
  done
done

echo "FIVE_ARMS_DONE $(date -Iseconds)"
