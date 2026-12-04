#!/bin/bash
# Recompute every published number that results/ can back, on CPU, and compare with the published files (exact match).
#   PY=python3 [LF_REFS=dir with atithi.txt chander.txt monihara.txt pather.txt] bash tools/verify_published.sh
# Needs numpy + jiwer 4.0.0 (env/requirements-score.txt). No GPU, no audio.
set -u -o pipefail
R=$(cd "$(dirname "$0")/.." && pwd); B=$R/bench; PY=${PY:-${SCORE_PY:-python3}}
T=$(mktemp -d); fail=0
cd "$B"
echo "== accuracy: per-utterance files -> WER/CER, paired bootstrap intervals, no-speech (results/per_utterance)"
$PY score_accuracy.py --dir "$R/results/per_utterance" --out "$T/acc.json" --check "$R/results/xarch/XAB_SCORES.json" \
    --check-tug "$R/results/rumble_vs_whisper/TUG_SCORES.json" | tail -3 || fail=1
echo "== batch-1 latency + concurrency: raw run files -> tables (results/raw)"
$PY score_speed.py --raw "$R/results/raw" --out "$T/speed.json" --check "$R/results/xarch/XAB_SCORES.json" | tail -1 || fail=1
LF_REFS=${LF_REFS:-${DATA_ROOT:-/nonexistent}/longform/refs}
if [ -f "$LF_REFS/pather.txt" ]; then
  echo "== long-form: shipped hypotheses + book texts -> WER/CER on the frozen spans (results/longform)"
  rows=(); for f in "$R"/results/longform/rows_RTX_A6000_*_r*.json; do b=$(basename "$f" .json); l=${b#rows_RTX_A6000_}; rows+=("${l%_r*}|r${l##*_r}=$f"); done
  $PY longform_score.py --refs-dir "$LF_REFS" --spans "$R/data/longform/SPANS.json" --rows "${rows[@]}" --out "$T/lf.json" \
      --check "$R/results/xarch/XAB_SCORES.json" --check-key RTX_A6000 | tail -1 || fail=1
  rows=(); for a in R16 R8 VS16 VS4 TW TC4; do rows+=("$a|old=$R/results/longform/rows_RTX_A6000_accuracy-decode_$a.json"); done
  $PY longform_score.py --refs-dir "$LF_REFS" --spans "$R/data/longform/SPANS.json" --rows "${rows[@]}" --out "$T/lf_acc.json" \
      --check "$R/results/xarch/XAB_SCORES.json" --check-key A6000_existing | tail -1 || fail=1
else
  echo "== long-form: skipped (fetch the 4 book texts first, see data/longform/README.md, then set LF_REFS)"
fi
rm -rf "$T"
[ $fail = 0 ] && echo "VERIFY: all recomputed numbers match the published files" || { echo "VERIFY: differences found"; exit 1; }
