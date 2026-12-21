#!/bin/bash
# Train the U-Net sound-only baseline on BatVision V2 with the paper's settings and
# evaluate it on the test split with the repository's own test.py (batch 1: its
# stats-saving step only works with batch_size 1, the config default).
# Env: DATA (default /data/BatvisionV2), OUT (default /out), EPOCHS (80), BS (256),
#      LR (0.002), EVAL_EPOCHS ("50 80"), NAME (bv2_paper).
set -eo pipefail
DATA=${DATA:-/data/BatvisionV2}
OUT=${OUT:-/out}
EPOCHS=${EPOCHS:-80}
BS=${BS:-256}
LR=${LR:-0.002}
EVAL_EPOCHS=${EVAL_EPOCHS:-"50 80"}
NAME=${NAME:-bv2_paper}
SRC=/workspace/UNetSoundOnly
mkdir -p "$OUT/eval/batvisionv2/test"
COMMON=(dataset=batvisionv2 "dataset.dataset_dir=$DATA" "hydra.run.dir=$OUT" hydra.job.chdir=True)

python3 "$SRC/train.py" "${COMMON[@]}" mode=train "mode.experiment_name=$NAME" \
    "mode.epochs=$EPOCHS" "mode.batch_size=$BS" "mode.learning_rate=$LR" \
    mode.optimizer=AdamW mode.saving_checkpoints=10 2>&1 | tee "$OUT/train.log"
EXP="unet_256_batvisionv2_BS${BS}_Lr${LR}_AdamW_${NAME}"
if [ ! -f "$OUT/checkpoints/$EXP/checkpoint_${EPOCHS}.pth" ]; then
    echo "[demo] RESULT: FAIL (no checkpoint after training; see $OUT/train.log)"; exit 1
fi
STATUS=PASS
for E in $EVAL_EPOCHS; do
    python3 "$SRC/test.py" "${COMMON[@]}" mode=test "mode.experiment_name=$EXP" \
        "mode.checkpoints=$E" mode.batch_size=1 2>&1 | tee "$OUT/test_epoch$E.log"
    RMSE=$(grep -oP '^RMSE: \K[0-9.]+' "$OUT/test_epoch$E.log" || true)
    if [ -z "$RMSE" ]; then echo "[demo] epoch $E: test failed"; STATUS=FAIL; continue; fi
    # Pass criterion: RMSE within 15 % of the paper's U-Net BV2 AO value (2.676 m, Table II).
    OK=$(python3 -c "print('yes' if abs($RMSE-2.676)/2.676 <= 0.15 else 'no')")
    echo "[demo] epoch $E: test RMSE $RMSE m (paper 2.676 m), within 15 %: $OK"
    [ "$E" = "$EPOCHS" ] && [ "$OK" = no ] && STATUS=FAIL
done
echo "[demo] RESULT: $STATUS"
