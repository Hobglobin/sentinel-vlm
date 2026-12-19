#!/usr/bin/env bash
# Reproduce one configuration end to end, from downloaded data to DFC2020 val/test numbers.
#
#   LABELS=worldcover ./reproduce.sh   # run 3, the released model (default)
#   LABELS=nosav      ./reproduce.sh   # run 2: MODIS labels, savanna treated as unlabelled
#   LABELS=modis      ./reproduce.sh   # run 1: MODIS labels as published in SEN12MS
#
# Before running: scripts/download_sen12ms.sh, and the DFC2020 release unpacked in data/raw/dfc2020
# (see README). Each step writes logs/steps/<name>.done, so a re-run skips finished steps.
# Long runs: setsid nohup ./reproduce.sh >> logs/reproduce.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
LABELS=${LABELS:-worldcover}
mkdir -p logs/steps data/meta

step() {
  local name=${LABELS}_$1; shift
  if [ -f logs/steps/$name.done ]; then echo "skip $name (done)"; return 0; fi
  echo "[$(date -u +%T)] START $name"
  if "$@" > logs/$name.log 2>&1; then touch logs/steps/$name.done; echo "[$(date -u +%T)] DONE  $name"
  else echo "FAILED $name, see logs/$name.log"; tail -20 logs/$name.log; exit 1; fi
}

# Shared: SEN12MS index and DFC2020 evaluation arrays (label-independent).
LABELS=shared step index $PY scripts/01_index_sen12ms.py
LABELS=shared step dfc   $PY scripts/05_prepare_dfc2020.py --out data/proc_shared

case $LABELS in
  worldcover)
    LABELS=shared step worldcover $PY scripts/07_worldcover_labels.py
    SEL=(--index data/meta/sen12ms_index_wc.parquet); TXT=(--no-savanna --n-pos 2 --n-neg 3 --hard-neg) ;;
  nosav) SEL=(--no-savanna --max-savanna 0.2); TXT=(--no-savanna --n-pos 2 --n-neg 3 --hard-neg) ;;
  modis) SEL=(); TXT=() ;;
  *) echo "LABELS must be worldcover, nosav or modis"; exit 1 ;;
esac

P=data/proc_$LABELS
mkdir -p $P
for f in dfc_val.f16 dfc_test.f16 dfc_val.parquet dfc_test.parquet; do
  [ -e $P/$f ] || ln -s ../proc_shared/$f $P/$f
done

step select $PY scripts/02_select_patches.py "${SEL[@]}" --out data/meta/selection_$LABELS.parquet
step arrays $PY scripts/03_build_arrays.py --selection data/meta/selection_$LABELS.parquet --out $P
step text   $PY scripts/04_make_text.py --proc $P "${TXT[@]}"
step dofa   $PY scripts/06_cache_dofa.py --proc $P
step b1     $PY scripts/baseline_b1_linear.py --proc $P --out runs/$LABELS/b1_linear
step s1     $PY scripts/train.py --stage 1 --proc $P --out runs/$LABELS/s1
step s2     $PY scripts/train.py --stage 2 --init runs/$LABELS/s1 --proc $P --out runs/$LABELS/s2
step val    $PY scripts/eval_dfc.py --ckpt runs/$LABELS/s2/best --split val  --proc $P --captions 50
step analyze $PY scripts/analyze.py --ckpt runs/$LABELS/s2/best --proc $P
step test   $PY scripts/eval_dfc.py --ckpt runs/$LABELS/s2/best --split test --proc $P --captions 50
echo "finished: results in runs/$LABELS/s2/best/"
