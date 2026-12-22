#!/bin/bash
# Survey round 11: second backbone (DenseNet-121, B1-B3) and the planted-marker test (B4) on MURA wrist.
#   bash submit_threshold_r11.sh weights            -> on a CPU machine: downloads the DenseNet-121 ImageNet weights once
#   bash submit_threshold_r11.sh dense_train        -> 3 GPU jobs (seeds 1-3), about 1 h each
#   bash submit_threshold_r11.sh dense_explain      -> 3 GPU jobs, after the 3 dense_train jobs have finished
#   bash submit_threshold_r11.sh dense_analyze      -> CPU on a CPU machine, a few minutes
#   bash submit_threshold_r11.sh marker_train       -> 12 GPU jobs: marker 16 and 8 px x rho 0.95 and 0.5 x seeds 1-3, about 1 h each
#   bash submit_threshold_r11.sh marker_eval        -> 12 GPU jobs, after marker_train; about 20 min each
#   bash submit_threshold_r11.sh marker_analyze     -> CPU on a CPU machine, under a minute
#   bash submit_threshold_r11.sh status             -> what has finished
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(dirname "$HERE")"; source "$ROOT/config.sh"
IMAGE_ROOT=${MURA_ROOT:?set MURA_ROOT to your MURA-v1.1 folder}; MODE="$1"; R=XR_WRIST; OD="$ROOT/out/threshold_densenet"; OP="$ROOT/out/planted_thr"; mkdir -p "$OD" "$OP"
SIZES="16 8"; RHOS="0.95 0.5"; SEEDS="1 2 3"
case "$MODE" in
  weights)
    python -c "import torchvision; torchvision.models.densenet121(weights='IMAGENET1K_V1'); print('DenseNet-121 weights cached')" ;;
  dense_train)
    for S in $SEEDS; do
      F=$(bash "$HERE/make_job.sh" "$TEMPLATE_FM" "thr_dn_train_s$S" 04:00:00 \
        "python thr_train.py --image-root $IMAGE_ROOT --region $R --seed $S --arch densenet121 --workers 2 --out $OD/train_s$S")
      qsub "$F"
    done ;;
  dense_explain)
    for S in $SEEDS; do
      [ -f "$OD/train_s$S/best_model.pt" ] || { echo "train_s$S not finished"; continue; }
      F=$(bash "$HERE/make_job.sh" "$TEMPLATE_FM" "thr_dn_expl_s$S" 08:00:00 \
        "python thr_explain.py --image-root $IMAGE_ROOT --region $R --model $OD/train_s$S/best_model.pt --seed $S --out $OD/explain_s$S")
      qsub "$F"
    done ;;
  dense_analyze)
    cd "$ROOT/code" && python thr_analyze.py --root "$OD" | tee "$OD/analyze_output.txt" && python thr_pooled.py --root "$OD" | tee "$OD/pooled_output.txt" ;;
  marker_train)
    for M in $SIZES; do for RH in $RHOS; do for S in $SEEDS; do
      N="m${M}_r${RH}_s${S}"
      F=$(bash "$HERE/make_job.sh" "$TEMPLATE_FM" "thr_mk_$N" 04:00:00 \
        "python thr_train.py --image-root $IMAGE_ROOT --region $R --seed $S --marker-size $M --rho $RH --workers 2 --out $OP/$N/train")
      qsub "$F"
    done; done; done ;;
  marker_eval)
    for M in $SIZES; do for RH in $RHOS; do for S in $SEEDS; do
      N="m${M}_r${RH}_s${S}"
      [ -f "$OP/$N/train/best_model.pt" ] || { echo "$N not trained yet"; continue; }
      F=$(bash "$HERE/make_job.sh" "$TEMPLATE_FM" "thr_mk_eval_$N" 02:00:00 \
        "python thr_planted.py --image-root $IMAGE_ROOT --region $R --model $OP/$N/train/best_model.pt --out $OP/$N")
      qsub "$F"
    done; done; done ;;
  marker_analyze)
    cd "$ROOT/code" && python thr_planted_analyze.py --root "$OP" | tee "$OP/b4_output.txt" ;;
  status)
    echo "DenseNet trained: $(ls $OD/train_s*/best_model.pt 2>/dev/null | wc -l)/3   explained: $(ls $OD/explain_s*/b2_cascade.csv 2>/dev/null | wc -l)/3"
    echo "Marker trained:   $(ls $OP/m*/train/best_model.pt 2>/dev/null | wc -l)/12  evaluated: $(ls $OP/m*/planted_auc.json 2>/dev/null | wc -l)/12"
    qstat -u "$USER" 2>/dev/null | tail -n +6 ;;
  *) echo "usage: bash $0 weights|dense_train|dense_explain|dense_analyze|marker_train|marker_eval|marker_analyze|status"; exit 1 ;;
esac
