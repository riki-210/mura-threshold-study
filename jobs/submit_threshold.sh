#!/bin/bash
# Threshold study for the survey (B1/B2/B3 cut-offs) on a standard ResNet-50, MURA wrist, official split.
#   bash submit_threshold.sh preflight          -> runs on the login node, prints counts and REGION_TO_USE (no GPU)
#   bash submit_threshold.sh train   [REGION]   -> 3 GPU jobs (seeds 1-3), about 1 h each
#   bash submit_threshold.sh explain [REGION]   -> 3 GPU jobs, start only after all 3 training jobs finished
#   bash submit_threshold.sh analyze            -> runs on the login node (CPU, a few minutes), prints the tables
# REGION defaults to XR_WRIST; use XR_HAND only if preflight says XR_WRIST is not found.
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(dirname "$HERE")"; source "$ROOT/config.sh"
MURA_ROOT=${MURA_ROOT:?set MURA_ROOT to your MURA-v1.1 folder}
MODE="$1"; R="${2:-XR_WRIST}"; OUT="$ROOT/out/threshold"; mkdir -p "$OUT"
case "$MODE" in
  preflight)
    cd "$ROOT/code" && python thr_preflight.py --image-root "$MURA_ROOT" ;;
  train)
    for S in 1 2 3; do
      F=$(bash "$HERE/make_job.sh" "$TEMPLATE_FM" "thr_train_s$S" 04:00:00 \
        "python thr_train.py --image-root $MURA_ROOT --region $R --seed $S --workers 2 --out $OUT/train_s$S")
      qsub "$F"
    done ;;
  explain)
    for S in 1 2 3; do
      if [ ! -f "$OUT/train_s$S/best_model.pt" ]; then echo "train_s$S not finished: $OUT/train_s$S/best_model.pt missing"; continue; fi
      F=$(bash "$HERE/make_job.sh" "$TEMPLATE_FM" "thr_expl_s$S" 08:00:00 \
        "python thr_explain.py --image-root $MURA_ROOT --region $R --model $OUT/train_s$S/best_model.pt --seed $S --out $OUT/explain_s$S")
      qsub "$F"
    done ;;
  analyze)
    cd "$ROOT/code" && python thr_analyze.py --root "$OUT" | tee "$OUT/analyze_output.txt" ;;
  *) echo "usage: bash $0 preflight|train|explain|analyze [XR_WRIST|XR_HAND]"; exit 1 ;;
esac
