#!/bin/bash
# Single-GPU runner (no scheduler needed). Run steps in order; each step is resumable.
#   source bench/config.env
#   bash bench/run_local.sh verify-published      # CPU only: recompute every published number from results/ (no GPU, no audio)
#   bash bench/run_local.sh accuracy              # decodes: SVQ, code-mixed sets, no-speech (3 models; QUANT=1 adds FP8 / NVFP4)
#   bash bench/run_local.sh score-accuracy        # export + score your decodes, compare with the published numbers
#   bash bench/run_local.sh latency               # batch-1 latency matrix (ABBA, fresh engine per run)
#   bash bench/run_local.sh concurrency           # vLLM servers: closed-loop load test + long-audio wall time (+ faster-whisper long-audio)
#                                                 # MODE=like (default, published like-for-like) | best (each model at its best,
#                                                 # run on 12 CPU cores) | previous (first, superseded release); see serve_bench.sh
#   bash bench/run_local.sh score-speed           # latency / concurrency / long-form tables from your runs
#   bash bench/run_local.sh smoke                 # all of the above on small subsets (about 30 min on one RTX A6000 once data and models exist),
#                                                 # outputs in $WORK_DIR/smoke
set -u
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE")
: "${DATA_ROOT:?source bench/config.env}" "${MODEL_DIR:?}" "${WORK_DIR:?}" "${VLLM_ENV:?}"
SCORE_PY=${SCORE_PY:-$VLLM_ENV/bin/python}
STEP=${1:?step}; shift || true
SMOKE=${SMOKE:-0}
# smoke outputs live in $WORK_DIR/smoke: the decoders and the latency driver resume finished parts, so a smoke run in
# the same folder would make a later full run skip them (50-clip results scored as the full set)
[ "$SMOKE" = 1 ] && [ "$(basename "$WORK_DIR")" != smoke ] && WORK_DIR=$WORK_DIR/smoke
# MODE=best / previous server runs live in $WORK_DIR/<mode> for the same reason (score-speed averages every session of an
# arm it finds under raw/)
MODE=${MODE:-like}; export MODE
[ "$MODE" != like ] && [ "$(basename "$WORK_DIR")" != "$MODE" ] && WORK_DIR=$WORK_DIR/$MODE
mkdir -p "$WORK_DIR"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
fwld() { local sp; sp=$("$FW_ENV/bin/python" -c "import site; print(site.getsitepackages()[0])")
         echo "$sp/nvidia/cublas/lib:$sp/nvidia/cudnn/lib:$sp/nvidia/cuda_nvrtc/lib:$sp/nvidia/cuda_runtime/lib"; }
SVQ=$(ls "$DATA_ROOT"/svq/svq_*.jsonl 2>/dev/null | sort | paste -sd, -)
ACC=$WORK_DIR/accuracy; EXP=$WORK_DIR/per_utterance
LIM=""; [ "$SMOKE" = 1 ] && LIM="--limit 50"
ARMS_ACC="R16 VS16 TW TC4"; [ "${QUANT:-0}" = 1 ] && ARMS_ACC="R16 R8 VS16 VS4 TW TC4"

decode_arm() {   # $1 = arm code
  local a=$1 parts=(--part "svq=$SVQ")
  if [ "$SMOKE" != 1 ] && [ -f "$DATA_ROOT/codemix/cm_spring.jsonl" ]; then
    parts+=(--part "cm_spring=$DATA_ROOT/codemix/cm_spring.jsonl" --part "cm_mucs_blind=$DATA_ROOT/codemix/cm_mucs_blind.jsonl")
  fi
  local ns="$DATA_ROOT/nospeech/manifest.jsonl"
  case $a in
    R16|R8) local m=$MODEL_DIR/Rumble-2-Flash-bn; [ $a = R8 ] && m=$MODEL_DIR/Rumble-2-Flash-bn-FP8
            "$VLLM_ENV/bin/python" -s "$HERE/decode_accuracy.py" --kind rumble --model "$m" --out "$ACC/$a" --label $a "${parts[@]}" $LIM
            "$VLLM_ENV/bin/python" -s "$HERE/decode_nospeech.py" --kind rumble --model "$m" --manifest "$ns" --out "$ACC/$a/nospeech.jsonl" $LIM ;;
    VS16|VS4) local m=$MODEL_DIR/Voxtral-Mini-Slim-bn; [ $a = VS4 ] && m=$MODEL_DIR/Voxtral-Mini-Slim-bn-NVFP4
            "$VLLM_ENV/bin/python" -s "$HERE/decode_accuracy.py" --kind voxtral --model "$m" --out "$ACC/$a" --label $a "${parts[@]}" $LIM
            "$VLLM_ENV/bin/python" -s "$HERE/decode_nospeech.py" --kind voxtral --model "$m" --manifest "$ns" --out "$ACC/$a/nospeech.jsonl" $LIM ;;
    TW)     "$VLLM_ENV/bin/python" -s "$HERE/decode_accuracy.py" --kind whisper_vllm --model "$MODEL_DIR/tugstugi-whisper-medium" \
                --out "$ACC/$a" --label $a "${parts[@]}" --nospeech "$ns" $LIM ;;
    TC4)    LD_LIBRARY_PATH=$(fwld):${LD_LIBRARY_PATH:-} "$FW_ENV/bin/python" -s "$HERE/decode_accuracy.py" --kind whisper_ct2 \
                --model "$MODEL_DIR/tugstugi-whisper-medium-ct2-fp16" --beam 4 --out "$ACC/$a" --label $a "${parts[@]}" --nospeech "$ns" $LIM ;;
  esac
}

case $STEP in
  verify-published)
    bash "$REPO/tools/verify_published.sh" ;;
  accuracy)
    for a in $ARMS_ACC; do decode_arm $a; done ;;
  score-accuracy)
    rm -rf "$EXP"; mkdir -p "$EXP"
    for a in $ARMS_ACC; do
      [ -f "$ACC/$a/dev_svq/predictions.json" ] && $SCORE_PY "$HERE/export_predictions.py" --set svq --arm $a --pred "$ACC/$a/dev_svq/predictions.json" --out "$EXP"
      for s in cm_spring cm_mucs_blind; do
        [ -f "$ACC/$a/dev_$s/predictions.json" ] && $SCORE_PY "$HERE/export_predictions.py" --set $s --arm $a --pred "$ACC/$a/dev_$s/predictions.json" --out "$EXP"
      done
      if [ -f "$ACC/$a/nospeech.jsonl" ]; then $SCORE_PY "$HERE/export_predictions.py" --set nospeech --arm $a --pred "$ACC/$a/nospeech.jsonl" --out "$EXP"
      elif [ -f "$ACC/$a/dev_nospeech/predictions.json" ]; then $SCORE_PY "$HERE/export_predictions.py" --set nospeech --arm $a --pred "$ACC/$a/dev_nospeech/predictions.json" --out "$EXP"; fi
    done
    # code-mixed references are the original transcripts here (see data/README.md), so only SVQ and no-speech are scored;
    # every set is compared with the published hypotheses
    rm -rf "$EXP/_svq_only"; mkdir -p "$EXP/_svq_only"; cp -r "$EXP/svq" "$EXP/_svq_only/" 2>/dev/null; cp -r "$EXP/nospeech" "$EXP/_svq_only/" 2>/dev/null
    if [ "$SMOKE" = 1 ]; then      # 50 clips: WER is not comparable with the full-set numbers; the hypothesis agreement below is the check
      $SCORE_PY "$HERE/score_accuracy.py" --dir "$EXP/_svq_only" --out "$WORK_DIR/acc_scores.json"
    else
      $SCORE_PY "$HERE/score_accuracy.py" --dir "$EXP/_svq_only" --out "$WORK_DIR/acc_scores.json" --check "$REPO/results/xarch/XAB_SCORES.json" --tol ${TOL:-0.5}
    fi
    $SCORE_PY "$HERE/compare_hyps.py" --published-dir "$REPO/results/per_utterance" --mine-dir "$EXP" --out "$WORK_DIR/hyp_agreement.json" ;;
  latency)
    ARMS=${ARMS:-R16 VS16 TW TC4}; B=${BLOCKS:-4}; L=${LIMIT:-}
    [ "$SMOKE" = 1 ] && { ARMS="R16 VS16 TW"; B=2; L=50; }
    TAG=${TAG:-lat600} ARMS="$ARMS" BLOCKS=$B LIMIT=$L WORKLOAD=${WORKLOAD:-$DATA_ROOT/workloads/latency600} bash "$HERE/latency_matrix.sh" ;;
  concurrency)
    if [ "$SMOKE" = 1 ]; then
      OUT=$WORK_DIR/raw/concurrency/smoke CONFIGS="R16 VS16 TW" REPS=1 LEVELS=1,16 DURATION=15 WARMUP=5 LF=1 LF_LIMIT=1 CT2_LF=0 bash "$HERE/serve_bench.sh"
    else
      [ -n "${CONFIGS:-}" ] && export CONFIGS              # default per MODE (serve_bench.sh): like R16 VS16 TW, best R16 VS4 TW
      OUT=$WORK_DIR/raw/concurrency/full REPS=${REPS:-2} bash "$HERE/serve_bench.sh"
    fi ;;
  score-speed)
    $SCORE_PY "$HERE/score_speed.py" --raw "$WORK_DIR/raw" --out "$WORK_DIR/speed_scores.json"
    rows=(); for f in "$WORK_DIR"/raw/concurrency/*/lf_*_r*_*.json; do
      [ -f "$f" ] || continue; case $f in *.pieces.json) continue ;; esac     # longform_run.py's chunking sidecar
      b=$(basename "$f" .json); rows+=("$b=$f"); done
    if [ "$SMOKE" = 1 ]; then
      echo "(smoke: 1 audiobook decoded per model; the long-form scorer needs all 4, so it is skipped)"
    elif [ ${#rows[@]} -gt 0 ] && [ -d "$DATA_ROOT/longform/refs" ]; then
      $SCORE_PY "$HERE/longform_score.py" --refs-dir "$DATA_ROOT/longform/refs" --spans "$REPO/data/longform/SPANS.json" \
          --rows "${rows[@]}" --out "$WORK_DIR/longform_scores.json" || echo "(long-form scoring failed; it needs all 4 recordings of every run)"
    fi ;;
  smoke)
    SMOKE=1 bash "$0" accuracy && SMOKE=1 bash "$0" score-accuracy; SMOKE=1 bash "$0" latency; SMOKE=1 bash "$0" concurrency
    SMOKE=1 bash "$0" score-speed ;;
  *) echo "unknown step $STEP"; exit 2 ;;
esac
